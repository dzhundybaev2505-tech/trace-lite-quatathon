"""TRACE Lite: граф переводов, цепочки посредников, сообщества, визуализация."""
from __future__ import annotations
from collections import defaultdict
import networkx as nx
import pandas as pd
from pyvis.network import Network
from scoring import money
COLORS = {"high": "#e53935", "medium": "#fbc02d", "low": "#43a047"}
def build_graph(tx: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for row in tx.itertuples(index=False):
        u, v = row.sender_account, row.receiver_account
        if graph.has_edge(u, v):
            edge = graph[u][v]
            edge["amount"] += row.amount
            edge["count"] += 1
            edge["max_risk"] = max(edge["max_risk"], row.risk_score)
        else:
            graph.add_edge(u, v, amount=row.amount, count=1, max_risk=row.risk_score)
    return graph
def neighborhood(graph: nx.DiGraph, account: str, hops: int = 1) -> list[str]:
    """Соседи счёта в обе стороны; ближние идут первыми."""
    undirected = graph.to_undirected(as_view=True)
    distances = nx.single_source_shortest_path_length(undirected, account, cutoff=hops)
    return sorted(distances, key=lambda node: (distances[node], node))
def find_mule_chains(tx: pd.DataFrame, max_gap_minutes: int = 60,
                     min_nodes: int = 3, max_nodes: int = 8,
                     limit: int = 300) -> list[dict]:
    """Цепочки A→B→C: каждый следующий перевод позже и на 80–105% предыдущей суммы."""
    rows = list(tx.sort_values("timestamp", kind="stable").itertuples(index=False))
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.sender_account != row.receiver_account:
            outgoing[row.sender_account].append(row)
            incoming[row.receiver_account].append(row)
    gap = pd.Timedelta(minutes=max_gap_minutes)
    def linked(a, b) -> bool:
        return (a.timestamp < b.timestamp <= a.timestamp + gap
                and 0.8 * a.amount <= b.amount <= 1.05 * a.amount)
    chains: list[dict] = []
    budget = 100_000  # защита от комбинаторного взрыва
    def extend(path: list, nodes: list) -> None:
        nonlocal budget
        budget -= 1
        if budget < 0 or len(chains) >= limit:
            return
        last = path[-1]
        following = [
            nxt for nxt in outgoing.get(last.receiver_account, [])
            if linked(last, nxt) and nxt.receiver_account not in nodes
        ] if len(nodes) < max_nodes else []
        for nxt in following:
            extend(path + [nxt], nodes + [nxt.receiver_account])
        if not following and len(nodes) >= min_nodes:
            minutes = (last.timestamp - path[0].timestamp).total_seconds() / 60
            chains.append({
                "accounts": nodes,
                "tx_ids": [p.transaction_id for p in path],
                "start": path[0].timestamp,
                "minutes": round(minutes),
                "first_amount": path[0].amount,
                "last_amount": last.amount,
                "max_risk": max(p.risk_score for p in path),
            })
    for row in rows:
        if row.sender_account == row.receiver_account:
            continue
        # начинаем только с первого звена, чтобы не выводить хвосты цепочек
        if not any(linked(prev, row) for prev in incoming.get(row.sender_account, [])):
            extend([row], [row.sender_account, row.receiver_account])
    return sorted(chains, key=lambda c: (-c["max_risk"], -len(c["accounts"]), c["start"]))
def detect_communities(graph: nx.DiGraph, accounts: pd.DataFrame) -> list[dict]:
    undirected = nx.Graph()
    for u, v, data in graph.edges(data=True):
        if u == v:
            continue
        weight = data["count"]
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += weight
        else:
            undirected.add_edge(u, v, weight=weight)
    if undirected.number_of_edges() == 0:
        return []
    scores = dict(zip(accounts["account"], accounts["risk_score"]))
    result = []
    for members in nx.community.louvain_communities(undirected, weight="weight", seed=42):
        inside = graph.subgraph(members)
        result.append({
            "members": sorted(members, key=lambda a: (-scores.get(a, 0), a)),
            "size": len(members),
            "high_risk": sum(scores.get(a, 0) >= 70 for a in members),
            "avg_risk": round(sum(scores.get(a, 0) for a in members) / len(members), 1),
            "turnover": sum(d["amount"] for _, _, d in inside.edges(data=True)),
        })
    result.sort(key=lambda c: (-c["high_risk"], -c["avg_risk"], -c["size"]))
    return result
def render_graph(graph: nx.DiGraph, nodes: list[str], accounts: pd.DataFrame,
                 center: str | None = None, max_nodes: int = 150) -> str:
    """HTML интерактивного графа PyVis для списка узлов (по приоритету)."""
    shown = list(dict.fromkeys(nodes))[:max_nodes]
    info = accounts.set_index("account")
    by_risk = sorted(shown, key=lambda a: (-info.loc[a, "risk_score"], a))
    is_chain = (center is None and 3 <= len(shown) <= 8 and shown != by_risk
                and all(graph.has_edge(a, b) for a, b in zip(shown, shown[1:])))
    steps = set(zip(shown, shown[1:])) if is_chain else set()

    def short(value: float) -> str:
        if value >= 1_000_000:
            return f"{value / 1_000_000:.1f} млн ₸"
        if value >= 1_000:
            return f"{value / 1_000:.0f} тыс ₸"
        return money(value)

    net = Network(height="580px", width="100%", directed=True, cdn_resources="remote")
    for number, node in enumerate(shown):
        row = info.loc[node]
        score = int(row["risk_score"])
        level = "high" if score >= 70 else "medium" if score >= 40 else "low"
        place = ({"x": number * 220, "y": 0 if number % 2 == 0 else 130, "physics": False}
                 if is_chain else {})
        net.add_node(
            node,
            label=(f"{number + 1}. " if is_chain else "") + f"{node}\nриск {score}",
            title=(f"Счёт {node}, риск {score}/100\n"
                   f"Отправил: {money(row['out_amount'])} ({row['out_count']} перев.)\n"
                   f"Получил: {money(row['in_amount'])} ({row['in_count']} перев.)\n"
                   f"Признаки: {row['rules'] or 'нет'}"),
            color=COLORS[level],
            size=38 if node == center else 14 + score // 8,
            shape="star" if node == center else "dot",
            font={"size": 16, "color": "#212121", "strokeWidth": 4, "strokeColor": "#ffffff"},
            **place,
        )
    edges = list(graph.subgraph(shown).edges(data=True))
    crowded = sum(d["max_risk"] >= 70 for _, _, d in edges) > 20
    for u, v, data in edges:
        is_high = data["max_risk"] >= 70
        in_chain = (u, v) in steps
        show_label = in_chain or (is_high and (not crowded or center in (u, v)))
        net.add_edge(
            u, v,
            label=short(data["amount"]) if show_label else " ",
            title=f"{u} → {v}\n{data['count']} перев., {money(data['amount'])}",
            color="#e53935" if is_high else "#9e9e9e",
            width=5 if in_chain else min(7, 2 + data["count"]) if is_high else 1,
            arrowStrikethrough=False,
            font={"size": 14, "color": "#b71c1c", "strokeWidth": 4, "strokeColor": "#ffffff"},
        )
    net.barnes_hut(
        gravity=-12000,
        central_gravity=0.3,
        spring_length=180,
        spring_strength=0.02,
        damping=0.09,
        overlap=0.5,
    )
    page = net.generate_html()
    freeze = """<script>
if (typeof network !== 'undefined') {
    network.setOptions({ interaction: { hover: true, tooltipDelay: 100, navigationButtons: true } });
    var settle = function () {
        network.setOptions({ physics: false });
        network.fit();
    };
    network.once("stabilizationIterationsDone", settle);
    network.once("stabilized", settle);
    network.on("resize", function () { network.fit(); });
    setTimeout(settle, 4000);
}
</script></body>"""
    return page.replace("</body>", freeze)
