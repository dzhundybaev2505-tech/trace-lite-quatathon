"""TRACE Lite: интерфейс Streamlit."""
from __future__ import annotations
import hashlib
import html
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import extras
import graph_utils as gu
import scoring
ROOT = Path(__file__).parent
STATUSES = ["Не проверено", "Отметить для проверки", "Ложная тревога"]
DISCLAIMER = ("Система является помощником аналитика. Риск-скор — подсказка для "
              "проверки, а не основание для блокировки")
st.set_page_config(page_title="TRACE Lite", page_icon="🔎", layout="wide")
@st.cache_data(show_spinner="Анализируем транзакции…")
def run_analysis(data: bytes):
    return scoring.analyze(scoring.load_transactions(data))
def apply_status(key: str, ids: list[str]) -> None:
    for position, change in st.session_state[key]["edited_rows"].items():
        if "status" in change:
            st.session_state.statuses[ids[int(position)]] = change["status"]
    st.session_state.editor_version += 1
def account_features(account: str, tx: pd.DataFrame, accounts: pd.DataFrame):
    row = accounts.set_index("account").loc[account]
    own = tx[(tx.sender_account == account) | (tx.receiver_account == account)]
    return row, own.sort_values("timestamp")
def template_summary(account: str, row: pd.Series, own: pd.DataFrame) -> str:
    lines = [
        f"Черновик справки по счёту {account}",
        f"Риск-скор: {row.risk_score}/100 ({row.risk_level.lower()} уровень).",
        f"Исходящих: {row.out_count} на {scoring.money(row.out_amount)}; "
        f"входящих: {row.in_count} на {scoring.money(row.in_amount)}.",
        f"Операций высокого риска, связанных со счётом: {row.suspicious_count}.",
        f"Сработавшие признаки: {row.rules or 'нет'}.",
    ]
    top = own[own.reasons != ""].nlargest(3, "risk_score")
    if not top.empty:
        lines.append("Операции для проверки:")
        lines += [f"• {r.transaction_id} ({r.risk_score}): {r.reasons}"
                  for r in top.itertuples()]
    if row.risk_score >= 70:
        lines.append("Рекомендация: в первую очередь проверить назначение платежей, "
                     "связь с контрагентами и документы клиента.")
    elif row.risk_score >= 40:
        lines.append("Рекомендация: выборочно проверить отмеченные операции.")
    else:
        lines.append("Рекомендация: приоритетная проверка по этим данным не требуется.")
    lines.append(DISCLAIMER + ".")
    return "\n\n".join(lines)
def llm_summary(api_key: str, provider: str, model: str,
                row: pd.Series, own: pd.DataFrame) -> str:
    counts = {
        title: int(own.rules.str.split(",").apply(lambda r: key in r).sum())
        for key, title in scoring.RULE_TITLES.items()
    }
    features = {
        "риск_счёта": int(row.risk_score),
        "исходящих": int(row.out_count),
        "входящих": int(row.in_count),
        "сумма_исходящих": float(row.out_amount),
        "сумма_входящих": float(row.in_amount),
        "операций_высокого_риска": int(row.suspicious_count),
        "признаки_в_операциях_счёта": {k: v for k, v in counts.items() if v},
    }
    url = ("https://api.openai.com/v1/chat/completions" if provider == "OpenAI"
           else "https://openrouter.ai/api/v1/chat/completions")
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "temperature": 0.2, "messages": [
            {"role": "system", "content":
                "Ты помощник антифрод-аналитика. Составь краткий черновик справки на "
                "русском только по данным признакам. Не выдумывай факты, не называй "
                "клиента виновным, не предлагай блокировку."},
            {"role": "user", "content": str(features)},
        ]},
        timeout=40,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
def html_report(account: str, row: pd.Series, own: pd.DataFrame, status: dict) -> str:
    table = own[["transaction_id", "timestamp", "sender_account", "receiver_account",
                 "amount", "channel", "city", "risk_score", "reasons"]].copy()
    table["status"] = [status.get(i, STATUSES[0]) for i in table.transaction_id]
    summary = html.escape(template_summary(account, row, own)).replace("\n", "<br>")
    return (
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
        "<title>Досье TRACE Lite</title><style>body{font-family:Arial;margin:32px}"
        "table{border-collapse:collapse;font-size:12px}"
        "td,th{border:1px solid #ccc;padding:4px 8px}</style></head><body>"
        f"<h1>Досье по счёту {html.escape(account)}</h1><p>{summary}</p>"
        f"<h2>Операции</h2>{table.to_html(index=False, escape=True)}</body></html>"
    )
def match_crypto(crypto_bytes: bytes, tx: pd.DataFrame, minutes: int,
                 tolerance: float, include_incoming: bool) -> pd.DataFrame:
    crypto = scoring.read_csv_any(crypto_bytes)
    need = ["wallet", "timestamp", "amount", "linked_account"]
    missing = [c for c in need if c not in crypto.columns]
    if missing:
        raise scoring.DataError("В крипто-файле нет колонок: " + ", ".join(missing))
    crypto = crypto[need].copy()
    crypto["timestamp"] = scoring.parse_time(crypto["timestamp"])
    crypto["amount"] = scoring.parse_number(crypto["amount"])
    crypto["linked_account"] = crypto["linked_account"].fillna("").str.strip()
    bad = crypto["timestamp"].isna() | ~(crypto["amount"] > 0)
    if bad.any():
        raise scoring.DataError(f"Некорректные дата или сумма в {int(bad.sum())} строках.")
    sides = [("sender_account", "списание")]
    if include_incoming:
        sides.append(("receiver_account", "поступление"))
    found = []
    for column, direction in sides:
        merged = crypto.merge(tx, left_on="linked_account", right_on=column,
                              suffixes=("_crypto", "_bank"))
        delta = (merged.timestamp_crypto - merged.timestamp_bank).dt.total_seconds() / 60
        diff = (merged.amount_crypto - merged.amount_bank).abs() / merged.amount_crypto
        mask = (delta.abs() <= minutes) & (diff <= tolerance / 100)
        part = merged.loc[mask, [
            "wallet", "linked_account", "transaction_id", "timestamp_bank",
            "timestamp_crypto", "amount_bank", "amount_crypto", "risk_score"]].copy()
        part["direction"] = direction
        part["delta_minutes"] = delta[mask].round(1)
        part["difference_pct"] = (diff[mask] * 100).round(2)
        found.append(part)
    return pd.concat(found, ignore_index=True).sort_values(
        "risk_score", ascending=False)
st.markdown("""
<style>
@import url('https://googleapis.com');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(circle at top right, #161E35 0%, #090D16 55%); }
#MainMenu, footer { visibility: hidden; }
.hero-box {
    background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(14,165,233,0.12));
    border: 1px solid rgba(139,92,246,0.35);
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45);
}
.hero-title { font-size: 32px; font-weight: 800; background: linear-gradient(90deg, #C4B5FD, #38BDF8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.hero-sub { color: #94A3B8; font-size: 14px; margin-top: 6px; }
div[data-testid="stMetric"] {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-left: 4px solid #8B5CF6;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.35);
}
div[data-testid="stMetricValue"] { font-size: 28px; font-weight: 800; color: #F8FAFC; }
button[data-baseweb="tab"] {
    background: rgba(30, 41, 59, 0.6) !important;
    border-radius: 10px !important;
    padding: 8px 18px !important;
    margin-right: 8px !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, #7C3AED, #2563EB) !important;
    color: white !important;
}
.stDownloadButton>button, .stButton>button {
    background: linear-gradient(90deg, #7C3AED, #2563EB) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 22px !important;
    box-shadow: 0 4px 14px rgba(124, 58, 237, 0.4);
}
</style>
<div class="hero-box">
  <div class="hero-title">🛡️ TRACE Lite · AI Anti-Fraud Terminal</div>
  <div class="hero-sub">Follow the money. Reveal the network. Protect the people. · Команда «Цифровые единороги» (QUATATHON)</div>
</div>
""", unsafe_allow_html=True)
st.warning("⚖️ " + DISCLAIMER)
with st.sidebar:
    st.header("Данные")
    upload = st.file_uploader("CSV с транзакциями", type="csv")
    st.header("ИИ-ассистент (необязательно)")
    provider = st.selectbox("Провайдер", ["OpenAI", "OpenRouter"])
    api_key = st.text_input("API-ключ", type="password")
    model = st.text_input(
        "Модель", "gpt-4o-mini" if provider == "OpenAI" else "openai/gpt-4o-mini")
local_file = ROOT / "transactions.csv"
if upload is not None:
    data = upload.getvalue()
elif local_file.exists():
    data = local_file.read_bytes()
    st.sidebar.caption("Используется transactions.csv из папки проекта")
else:
    st.info("Загрузите CSV в боковой панели. Колонки: "
            + ", ".join(scoring.REQUIRED_COLUMNS))
    st.stop()
try:
    tx, accounts = run_analysis(data)
except scoring.DataError as error:
    st.error(f"Не удалось обработать файл. {error}")
    st.stop()
except Exception as error:
    st.error(f"Непредвиденная ошибка анализа: {error}")
    st.stop()
try:
    scoring.save_results(tx, ROOT / "results.csv")
except OSError as error:
    st.warning(f"Не удалось сохранить results.csv (файл открыт в Excel?): {error}")
file_hash = hashlib.md5(data).hexdigest()
if st.session_state.get("file_hash") != file_hash:
    st.session_state.file_hash = file_hash
    st.session_state.statuses = {}
    st.session_state.editor_version = 0
    st.session_state.pop("ai_text", None)
graph = gu.build_graph(tx)
account_ids = accounts.account.tolist()
kpi = st.columns(4)
kpi[0].metric("Транзакций", f"{len(tx):,}".replace(",", " "))
kpi[1].metric("Уникальных счетов", f"{len(accounts):,}".replace(",", " "))
kpi[2].metric("Общая сумма", scoring.money(tx.amount.sum()))
kpi[3].metric("Подозрительных (≥70)", int((tx.risk_score >= 70).sum()))
extras.overview(tx, accounts)
risky = accounts[accounts.risk_score >= 70].sort_values(
    ["suspicious_count", "out_amount"], ascending=False)
if not risky.empty:
    top_account = risky.account.iloc[0]
    top_row, top_own = account_features(top_account, tx, accounts)
    with st.container(border=True):
        st.subheader(f"🎯 Проверить в первую очередь: {top_account}")
        st.write(f"Риск {top_row.risk_score}/100 · подозрительных операций: "
                 f"{top_row.suspicious_count} · отправлено {scoring.money(top_row.out_amount)}")
        best = top_own.sort_values("risk_score", ascending=False).iloc[0]
        st.write(f"**Почему** (операция {best.transaction_id}): {best.reasons}")
        st.download_button(
            "Скачать досье",
            html_report(top_account, top_row, top_own,
                        st.session_state.statuses).encode("utf-8"),
            "top_account.html", "text/html", key="top_report")
tab_data, tab_queue, tab_graph, tab_extra = st.tabs([
    "1. Данные и обзор", "2. Очередь рисков",
    "3. Граф и цепочки", "4. Крипто-модуль и отчёты"])
with tab_data:
    extras.breakdown(tx)
    share = (tx.risk_score >= 70).mean()
    message = f"Доля операций с высоким риском: {share:.1%} (ориентир 4–12%)"
    if 0.04 <= share <= 0.12:
        st.success(message)
    else:
        st.info(message + ". Проверьте калибровку весов в scoring.py")
    left, right = st.columns(2)
    with left:
        st.subheader("Уровни риска")
        st.bar_chart(tx.risk_level.value_counts())
        st.subheader("Операции по часам")
        st.bar_chart(tx.timestamp.dt.hour.value_counts().sort_index())
    with right:
        st.subheader("Срабатывания правил")
        fired = [{"Правило": title,
                  "Операций": int(tx.rules.str.split(",").apply(lambda r: k in r).sum()),
                  "Вес": scoring.WEIGHTS[k]}
                 for k, title in scoring.RULE_TITLES.items()]
        st.dataframe(pd.DataFrame(fired), hide_index=True, use_container_width=True)
    st.subheader("Данные")
    st.dataframe(tx[scoring.REQUIRED_COLUMNS], hide_index=True, use_container_width=True)
    st.download_button("⬇️ Скачать results.csv", scoring.results_csv(tx),
                       "results.csv", "text/csv")
with tab_queue:
    extras.queue_presets(tx, accounts)
    col1, col2 = st.columns(2)
    levels = col1.multiselect("Уровень риска", ["Высокий", "Средний", "Низкий"],
                              default=["Высокий", "Средний"])
    query = col2.text_input("Поиск по счёту или ID операции").strip()
    view = tx[tx.risk_level.isin(levels)]
    if query:
        mask = False
        for column in ["transaction_id", "sender_account", "receiver_account"]:
            mask = mask | view[column].str.contains(query, case=False, regex=False)
        view = view[mask]
    view = view.sort_values("risk_score", ascending=False, kind="stable")
    if view.empty:
        st.info("Нет операций по выбранным фильтрам.")
    else:
        table = view[["transaction_id", "risk_score", "risk_level", "timestamp",
                      "sender_account", "receiver_account", "amount", "reasons"]].copy()
        table.insert(2, "status", [
            st.session_state.statuses.get(i, STATUSES[0]) for i in table.transaction_id])
        key = f"editor_{st.session_state.editor_version}"
        st.data_editor(
            table, key=key, hide_index=True, use_container_width=True,
            disabled=[c for c in table.columns if c != "status"],
            column_config={
                "transaction_id": st.column_config.TextColumn("Операция"),
                "status": st.column_config.SelectboxColumn(
                    "Статус", options=STATUSES, required=True),
                "risk_score": st.column_config.ProgressColumn(
                    "Риск", min_value=0, max_value=100, format="%d"),
                "risk_level": st.column_config.TextColumn("Уровень"),
                "timestamp": st.column_config.DatetimeColumn("Время"),
                "sender_account": st.column_config.TextColumn("Отправитель"),
                "receiver_account": st.column_config.TextColumn("Получатель"),
                "amount": st.column_config.NumberColumn("Сумма, ₸"),
                "reasons": st.column_config.TextColumn("Причины", width="large"),
            },
            on_change=apply_status, args=(key, table.transaction_id.tolist()),
        )
        chosen = st.selectbox("Подробно об операции", view.transaction_id.tolist())
        item = view[view.transaction_id == chosen].iloc[0]
        st.markdown(f"**Риск {item.risk_score} — {item.risk_level}**")
        for reason in filter(None, item.reasons.split("; ")):
            st.write("•", reason)
        parts = [(scoring.RULE_TITLES[k], scoring.WEIGHTS[k])
                 for k in item.rules.split(",") if k]
        ml_points = int(item.risk_score) - sum(p for _, p in parts)
        if ml_points > 0:
            parts.append(("ML-модель (Isolation Forest)", ml_points))
        st.markdown("**🧮 Из чего сложился балл**")
        if parts:
            table_parts = pd.DataFrame(parts, columns=["Признак", "Баллы"])
            st.bar_chart(table_parts.set_index("Признак"))
            st.dataframe(table_parts, hide_index=True, use_container_width=True)
            if table_parts["Баллы"].sum() > 100:
                st.caption("Сумма признаков больше 100, поэтому итог ограничен 100.")
        else:
            st.info("Признаки, добавляющие баллы, не обнаружены.")
    statuses_out = tx[["transaction_id", "risk_score"]].copy()
    statuses_out["status"] = [
        st.session_state.statuses.get(i, STATUSES[0]) for i in tx.transaction_id]
    st.download_button("Скачать статусы проверки",
                       statuses_out.to_csv(index=False).encode("utf-8-sig"),
                       "review_statuses.csv", "text/csv")
    st.subheader("Риск по счетам")
    st.dataframe(accounts.rename(columns={
        "account": "Счёт", "risk_score": "Риск", "risk_level": "Уровень",
        "out_count": "Исходящих", "in_count": "Входящих",
        "out_amount": "Отправлено, ₸", "in_amount": "Получено, ₸",
        "suspicious_count": "Подозрительных", "age_days": "Возраст, дн.",
        "rules": "Признаки"}), hide_index=True, use_container_width=True)
with tab_graph:
    st.caption("🔴 высокий риск (70–100) · 🟡 средний (40–69) · 🟢 низкий (0–39). "
               "Стрелка показывает, куда ушли деньги. Звезда — выбранный счёт.")
    sub_near, sub_chain, sub_group = st.tabs(
        ["Соседи счёта", "Цепочки посредников", "Сообщества (Louvain)"])
    with sub_near:
        suspicious = accounts[accounts.risk_score >= 70].sort_values(
            ["suspicious_count", "out_amount"], ascending=False).account.tolist()
        only = st.checkbox("Только подозрительные счета", value=bool(suspicious))
        options = suspicious if only and suspicious else account_ids
        center = st.selectbox("Счёт", options, key="graph_account")
        hops = st.radio("Глубина (шагов)", [1, 2], horizontal=True)
        nodes = gu.neighborhood(graph, center, hops)
        if len(nodes) > 150:
            st.info(f"Показаны 150 ближайших узлов из {len(nodes)}.")
        components.html(gu.render_graph(graph, nodes, accounts, center), height=600)
    with sub_chain:
        gap = st.slider("Макс. пауза между звеньями, мин", 5, 360, 60)
        chains = gu.find_mule_chains(tx, max_gap_minutes=gap)
        if not chains:
            st.info("Цепочки из 3 и более счетов не найдены.")
        else:
            chain_table = pd.DataFrame([{
                "№": n + 1, "Цепочка": " → ".join(c["accounts"]),
                "Узлов": len(c["accounts"]), "Начало": c["start"],
                "Минут": c["minutes"], "Первая сумма": c["first_amount"],
                "Последняя сумма": c["last_amount"], "Макс. риск": c["max_risk"],
            } for n, c in enumerate(chains)])
            st.dataframe(chain_table, hide_index=True, use_container_width=True)
            number = st.selectbox("Показать цепочку №", chain_table["№"].tolist())
            components.html(gu.render_graph(
                graph, chains[number - 1]["accounts"], accounts), height=600)
    with sub_group:
        groups = gu.detect_communities(graph, accounts)
        if not groups:
            st.info("Недостаточно связей для поиска сообществ.")
        else:
            st.dataframe(pd.DataFrame([{
                "Кластер": n + 1, "Счетов": g["size"], "Высокого риска": g["high_risk"],
                "Средний риск": g["avg_risk"], "Оборот внутри": g["turnover"],
            } for n, g in enumerate(groups)]), hide_index=True, use_container_width=True)
            number = st.selectbox("Показать кластер", range(1, len(groups) + 1))
            components.html(gu.render_graph(
                graph, groups[number - 1]["members"], accounts), height=600)
with tab_extra:
    st.subheader("Досье и ИИ-ассистент")
    account = st.selectbox("Счёт", account_ids, key="report_account")
    row, own = account_features(account, tx, accounts)
    file_id = hashlib.md5(account.encode()).hexdigest()[:8]
    col1, col2 = st.columns(2)
    col1.download_button(
        "Скачать отчёт по счёту (HTML)",
        html_report(account, row, own, st.session_state.statuses).encode("utf-8"),
        f"account_{file_id}.html", "text/html")
    col2.download_button(
        "Скачать операции счёта (CSV)",
        own.to_csv(index=False).encode("utf-8-sig"),
        f"account_{file_id}.csv", "text/csv")
    if st.button("🤖 ИИ-ассистент: объяснить счёт"):
        text, source = None, "Встроенный шаблон"
        if api_key:
            try:
                text = llm_summary(api_key, provider, model, row, own)
                source = f"{provider}, {model}"
            except Exception as error:
                st.warning(f"API недоступен, использован шаблон: {error}")
        st.session_state.ai_text = (
            account, source, text or template_summary(account, row, own))
    saved = st.session_state.get("ai_text")
    if saved and saved[0] == account:
        st.caption(f"Источник: {saved[1]}. Черновик требует проверки аналитиком.")
        st.write(saved[2])
    st.divider()
    st.subheader("Крипто-связи")
    st.caption("Колонки: wallet, timestamp, amount (в тенге), linked_account")
    crypto_file = st.file_uploader("CSV с крипто-переводами", type="csv")
    c1, c2, c3 = st.columns(3)
    window = c1.number_input("Окно по времени, мин", 1, 1440, 60)
    tolerance = c2.number_input("Допуск по сумме, %", 0.0, 30.0, 5.0)
    incoming = c3.checkbox("Учитывать поступления")
    if crypto_file is not None:
        try:
            matches = match_crypto(
                crypto_file.getvalue(), tx, window, tolerance, incoming)
            if matches.empty:
                st.info("Совпадений не найдено.")
            else:
                st.write(f"Найдено совпадений: {len(matches)}. "
                         "Совпадение по времени и сумме не доказывает связь операций.")
                st.dataframe(matches, hide_index=True, use_container_width=True)
                st.download_button(
                    "Скачать совпадения",
                    matches.to_csv(index=False).encode("utf-8-sig"),
                    "crypto_matches.csv", "text/csv")
        except scoring.DataError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Не удалось обработать крипто-файл: {error}")
