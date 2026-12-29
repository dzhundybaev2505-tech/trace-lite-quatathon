"""Дополнительные блоки интерфейса. Только отображение, скор не меняется."""
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import graph_utils as gu
from scoring import money


def has_rule(tx: pd.DataFrame, *keys: str) -> pd.Series:
    return tx["rules"].fillna("").apply(
        lambda value: any(k in value.split(",") for k in keys))


def overview(tx: pd.DataFrame, accounts: pd.DataFrame) -> None:
    statuses = st.session_state.get("statuses", {})
    high = tx[tx.risk_score >= 70]
    done = sum(statuses.get(i, "Не проверено") != "Не проверено"
               for i in high.transaction_id)
    st.progress(done / max(1, len(high)),
                text=f"Разобрано аналитиком: {done} из {len(high)} операций высокого риска")

    threshold = st.sidebar.slider("Порог отбора на проверку", 50, 95, 70)
    selected = tx[tx.risk_score >= threshold]
    involved = set(selected.sender_account) | set(selected.receiver_account)

    st.subheader(f"Что будет при пороге {threshold}")
    c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
    c1.metric("Операций", len(selected))
    c2.metric("Сумма операций на проверку", money(selected.amount.sum()))
    c3.metric("Доля от потока", f"{len(selected) / max(1, len(tx)):.1%}")
    c4.metric("Затронуто счетов", len(involved))
    st.caption("Слайдер не меняет риск-скор и results.csv.")

    st.subheader("Главные находки по датасету")
    a, b, c = st.columns(3)
    top = tx.sort_values(["risk_score", "amount"], ascending=False).iloc[0]
    with a.container(border=True):
        st.markdown("🚨 **Операция с высшим приоритетом**")
        st.write(f"{top.transaction_id}: риск {top.risk_score}/100, {money(top.amount)}")
        st.caption(top.reasons or "Нет отмеченных причин")
    lead = accounts.iloc[0]
    with b.container(border=True):
        st.markdown("🎯 **Счёт с высшим приоритетом**")
        st.write(f"{lead.account}: риск {lead.risk_score}/100")
        st.caption(lead.rules or "Нет отмеченных признаков")
    chains = gu.find_mule_chains(tx)
    with c.container(border=True):
        st.markdown("🔗 **Цепочка переводов для проверки**")
        if chains:
            chain = chains[0]
            st.write(" → ".join(chain["accounts"]))
            st.caption(f"За {chain['minutes']} мин, макс. риск {chain['max_risk']}/100")
        else:
            st.write("Не найдена")


def breakdown(tx: pd.DataFrame) -> None:
    st.subheader("Риски по городам и каналам")
    left, right = st.columns(2)
    for box, column, title in ((left, "city", "Город"), (right, "channel", "Канал")):
        table = (tx.assign(high=tx.risk_score >= 70)
                 .groupby(column)
                 .agg(total=("high", "size"), high=("high", "sum"), share=("high", "mean"))
                 .sort_values(["share", "high"], ascending=False))
        table["share"] = (table["share"] * 100).round(1)
        table.index.name = title
        table.columns = ["Всего", "Риск ≥70", "Доля, %"]
        box.dataframe(
            table, use_container_width=True,
            column_config={"Доля, %": st.column_config.ProgressColumn(
                "Доля, %", format="%.1f%%", min_value=0, max_value=100)})


def account_story(tx: pd.DataFrame, accounts: pd.DataFrame, account: str) -> None:
    own = tx[(tx.sender_account == account) | (tx.receiver_account == account)].copy()
    if own.empty:
        return

    st.markdown("**Почему стоит посмотреть этот счёт**")
    top = own[own.reasons != ""].sort_values("risk_score", ascending=False).head(3)
    if top.empty:
        st.write("Отмеченных причин по операциям нет.")
    for item in top.itertuples():
        direction = "исходящая" if item.sender_account == account else "входящая"
        st.write(f"• {item.transaction_id} ({direction}, риск {item.risk_score}): "
                 f"{item.reasons}")

    own["Направление"] = (own.sender_account == account).map(
        {True: "Исходящие", False: "Входящие"})
    st.markdown("**Движение денег во времени**")
    st.scatter_chart(own, x="timestamp", y="amount", color="Направление")

    if st.toggle("Показать связи счёта (1 шаг)", key="story_graph"):
        st.caption("🔴 риск ≥70 · 🟡 40–69 · 🟢 ниже 40 · ⭐ выбранный счёт · "
                   "стрелка: куда ушли деньги")
        graph = gu.build_graph(tx)
        nodes = gu.neighborhood(graph, account, 1)
        components.html(gu.render_graph(graph, nodes, accounts, account), height=600)


def queue_presets(tx: pd.DataFrame, accounts: pd.DataFrame) -> None:
    st.subheader("Быстрые сценарии и разбор счёта")
    left, right = st.columns([3, 1])
    preset = left.radio(
        "Сценарий",
        ["Все", "Высокий риск ≥70", "Массовый веер (fan_out)", "Быстрый транзит"],
        horizontal=True, key="preset")
    query = right.text_input("Поиск счёта / ID", key="preset_search").strip().lower()

    view = tx
    if preset == "Высокий риск ≥70":
        view = tx[tx.risk_score >= 70]
    elif preset == "Массовый веер (fan_out)":
        view = tx[has_rule(tx, "fan_out")]
    elif preset == "Быстрый транзит":
        view = tx[has_rule(tx, "transit_in", "transit_out")]

    if query:
        mask = pd.Series(False, index=view.index)
        for column in ("transaction_id", "sender_account", "receiver_account"):
            mask |= view[column].str.lower().str.contains(query, regex=False)
        view = view[mask]

    st.caption(f"Найдено операций: {len(view)}")
    if view.empty:
        st.info("Ничего не найдено. Измените сценарий или поиск.")
    else:
        st.dataframe(
            view.sort_values("risk_score", ascending=False)[
                ["transaction_id", "risk_score", "sender_account",
                 "receiver_account", "amount", "reasons"]],
            hide_index=True, use_container_width=True)

        involved = set(view.sender_account) | set(view.receiver_account)
        options = accounts[accounts.account.isin(involved)].account.tolist()
        if query:
            options.sort(key=lambda a: query not in a.lower())
        account = st.selectbox("Карточка счёта", options, key="card_account")
        row = accounts[accounts.account == account].iloc[0]
        sent = tx[tx.sender_account == account]

        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Риск-скор счёта", f"{row.risk_score}/100")
            c2.metric("Возраст счёта, дней",
                      "нет данных" if pd.isna(row.age_days) else int(row.age_days))
            c3.metric("Исходящих / входящих", f"{row.out_count} / {row.in_count}")
            st.progress(int(row.risk_score))
            st.write(f"**Оборот за период:** вход {money(row.in_amount)}, "
                     f"выход {money(row.out_amount)}.")
            if not sent.empty:
                st.write(f"**Частый канал отправки:** {sent.channel.mode().iloc[0]}. "
                         f"**Частый город:** {sent.city.mode().iloc[0]}.")
            st.write(f"**Признаки:** {row.rules or 'нет'}")
            account_story(tx, accounts, account)

            if not sent.empty:
                sample = sent.sort_values("risk_score", ascending=False).iloc[0]
                demo = pd.DataFrame([{
                    "wallet": "DEMO_WALLET_1",
                    "timestamp": sample.timestamp + pd.Timedelta(minutes=10),
                    "amount": sample.amount,
                    "linked_account": account,
                }])
                st.download_button(
                    "Скачать синтетический крипто-пример",
                    demo.to_csv(index=False).encode("utf-8"),
                    "crypto_demo.csv", "text/csv", key="crypto_demo")
                st.caption("Выдуманные данные только для демонстрации сопоставления.")

    st.divider()
    st.subheader("Очередь со статусами")
