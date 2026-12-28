"""Дополнительные блоки интерфейса. Только отображение, скор не меняется."""
import pandas as pd
import streamlit as st

import graph_utils as gu
from scoring import money


def has_rule(tx: pd.DataFrame, *keys: str) -> pd.Series:
    return tx["rules"].fillna("").apply(
        lambda value: any(k in value.split(",") for k in keys))


def overview(tx: pd.DataFrame, accounts: pd.DataFrame) -> None:
    threshold = st.sidebar.slider("Порог отбора на проверку", 50, 95, 70)
    selected = tx[tx.risk_score >= threshold]

    st.subheader(f"Что будет при пороге {threshold}")
    c1, c2 = st.columns(2)
    c1.metric("Операций на проверку", len(selected))
    c2.metric("Сумма операций на проверку", money(selected.amount.sum()))
    st.caption("Слайдер не меняет риск-скор и results.csv.")

    st.subheader("Главные находки по датасету")
    a, b, c = st.columns(3)
    top = tx.sort_values(["risk_score", "amount"], ascending=False).iloc[0]
    with a.container(border=True):
        st.markdown("**Операция с высшим приоритетом**")
        st.write(f"{top.transaction_id}: риск {top.risk_score}, {money(top.amount)}")
        st.caption(top.reasons or "Нет отмеченных причин")
    lead = accounts.iloc[0]
    with b.container(border=True):
        st.markdown("**Счёт с высшим приоритетом**")
        st.write(f"{lead.account}: риск {lead.risk_score}")
        st.caption(lead.rules or "Нет отмеченных признаков")
    chains = gu.find_mule_chains(tx)
    with c.container(border=True):
        st.markdown("**Цепочка переводов для проверки**")
        if chains:
            chain = chains[0]
            st.write(" → ".join(chain["accounts"]))
            st.caption(f"За {chain['minutes']} мин, макс. риск {chain['max_risk']}")
        else:
            st.write("Не найдена")


def breakdown(tx: pd.DataFrame) -> None:
    st.subheader("Риски по городам и каналам")
    for column, title in (("city", "Город"), ("channel", "Канал")):
        table = (tx.assign(high=tx.risk_score >= 70)
                 .groupby(column)
                 .agg(total=("high", "size"), high=("high", "sum"),
                      share=("high", "mean"))
                 .sort_values("share", ascending=False))
        table["share"] = (table["share"] * 100).round(1)
        table.index.name = title
        table.columns = ["Всего операций", "Риск ≥70", "Доля, %"]
        st.dataframe(table, use_container_width=True)


def queue_presets(tx: pd.DataFrame, accounts: pd.DataFrame) -> None:
    st.subheader("Быстрые сценарии")
    preset = st.radio(
        "Сценарий",
        ["Все", "Высокий риск ≥70", "Массовый веер (fan_out)", "Быстрый транзит"],
        horizontal=True, key="preset")
    view = tx
    if preset == "Высокий риск ≥70":
        view = tx[tx.risk_score >= 70]
    elif preset == "Массовый веер (fan_out)":
        view = tx[has_rule(tx, "fan_out")]
    elif preset == "Быстрый транзит":
        view = tx[has_rule(tx, "transit_in", "transit_out")]

    st.caption(f"Найдено операций: {len(view)}")
    st.dataframe(
        view.sort_values("risk_score", ascending=False)[
            ["transaction_id", "risk_score", "sender_account",
             "receiver_account", "amount", "reasons"]],
        hide_index=True, use_container_width=True)
    if view.empty:
        return

    involved = set(view.sender_account) | set(view.receiver_account)
    options = accounts[accounts.account.isin(involved)].account.tolist()
    account = st.selectbox("Карточка счёта", options, key="card_account")
    row = accounts[accounts.account == account].iloc[0]
    sent = tx[tx.sender_account == account]

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Риск-скор", f"{row.risk_score}/100")
        c2.metric("Возраст счёта, дней",
                  "нет данных" if pd.isna(row.age_days) else int(row.age_days))
        c3.metric("Исходящих / входящих", f"{row.out_count} / {row.in_count}")
        st.progress(int(row.risk_score))
        st.write(f"Вход за весь период: {money(row.in_amount)}. "
                 f"Выход: {money(row.out_amount)}.")
        if not sent.empty:
            st.write(f"Частый канал отправки: {sent.channel.mode().iloc[0]}. "
                     f"Частый город: {sent.city.mode().iloc[0]}.")
        st.write(f"Признаки: {row.rules or 'нет'}")
    st.divider()
    st.subheader("Очередь со статусами")
