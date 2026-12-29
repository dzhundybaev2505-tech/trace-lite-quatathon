from __future__ import annotations
import io, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
REQUIRED_COLUMNS = ["transaction_id", "timestamp", "sender_account", "receiver_account", "amount", "channel", "city", "sender_account_age_days"]
WEIGHTS = {"amount_spike": 32, "night": 18, "burst": 35, "new_account": 38, "transit_out": 55, "transit_in": 35, "fan_in": 45, "fan_out": 55, "structuring": 45, "impossible_travel": 25, "cycle": 60, "channel_switch": 15}
ML_MAX_POINTS = 15
RULE_TITLES = {"amount_spike": "Сумма выше типичной для счёта", "night": "Ночная операция", "burst": "Серия частых переводов", "new_account": "Крупный перевод с нового счёта", "transit_out": "Быстрый транзит (вывод)", "transit_in": "Быстрый транзит (поступление)", "fan_in": "Веер входящих переводов", "fan_out": "Массовый веер исходящих переводов (уникальный признак)", "structuring": "Дробление суммы чуть ниже порога", "impossible_travel": "Невозможный перелёт между городами", "cycle": "Циклический перевод по кругу", "channel_switch": "Ночная смена канала"}
RECEIVER_RULES = {"transit_in", "fan_in", "cycle"}
THRESHOLDS = [50_000, 100_000, 500_000, 1_000_000]
class DataError(ValueError):
    pass
def money(v: float) -> str:
    return f"{v:,.0f}".replace(",", " ") + " ₸"
def risk_level(s: int) -> str:
    return "Высокий" if s >= 70 else "Средний" if s >= 40 else "Низкий"
def read_csv_any(src) -> pd.DataFrame:
    raw = src if isinstance(src, bytes) else Path(src).read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise DataError("Файл пустой")
    sep = ";" if text.lstrip().splitlines()[0].count(";") > text.lstrip().splitlines()[0].count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    except pd.errors.ParserError:
        raise DataError("Не удалось прочитать CSV: проверьте разделители и число колонок")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df
def parse_time(s: pd.Series) -> pd.Series:
    text = s.fillna("").str.strip()
    p = pd.to_datetime(text, errors="coerce", format="ISO8601")
    r = p.isna()
    if r.any():
        p.loc[r] = pd.to_datetime(text[r], errors="coerce", format="mixed", dayfirst=True)
    return p
def parse_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.fillna("").str.replace(r"\s", "", regex=True).str.replace(",", "."), errors="coerce")
def load_transactions(src) -> pd.DataFrame:
    df = read_csv_any(src)
    miss = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if miss:
        raise DataError("Нет колонок: " + ", ".join(miss))
    df = df[REQUIRED_COLUMNS].reset_index(drop=True)
    for c in ["transaction_id", "sender_account", "receiver_account", "channel", "city"]:
        df[c] = df[c].fillna("").str.strip()
    df["timestamp"] = parse_time(df["timestamp"])
    df["amount"] = parse_number(df["amount"])
    df["sender_account_age_days"] = parse_number(df["sender_account_age_days"])
    df["channel"] = df["channel"].str.lower().replace("", "unknown")
    df["city"] = df["city"].replace("", "unknown")
    if df.empty:
        raise DataError("В файле нет операций")
    bad = df[["timestamp", "amount", "sender_account_age_days"]].isna().any(axis=1) | (df["sender_account"] == "") | (df["receiver_account"] == "")
    if bad.any():
        raise DataError("Неверные или пустые значения в строках: " + ", ".join(str(i + 2) for i in df.index[bad][:5]))
    return df
def _apply_rules(df: pd.DataFrame) -> list[dict]:
    n = len(df)
    hits = [dict() for _ in range(n)]
    ts = (df["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    hour = df["timestamp"].dt.hour.to_numpy()
    amount = df["amount"].to_numpy(dtype=float)
    age = df["sender_account_age_days"].to_numpy(dtype=float)
    sender = df["sender_account"].to_numpy()
    receiver = df["receiver_account"].to_numpy()
    city = df["city"].to_numpy()
    channel = df["channel"].to_numpy()
    t_txt = df["timestamp"].dt.strftime("%H:%M").to_numpy()
    by_s, by_r = defaultdict(list), defaultdict(list)
    for i in np.argsort(ts, kind="stable"):
        by_s[sender[i]].append(i)
        by_r[receiver[i]].append(i)
    q85 = float(np.quantile(amount, 0.85))
    for i in range(n):
        if hour[i] < 5:
            hits[i]["night"] = f"Ночная операция в {t_txt[i]} на {money(amount[i])}"
        if age[i] <= 31 and amount[i] >= q85:
            hits[i]["new_account"] = f"Молодому счёту {age[i]:.0f} дн., крупный перевод {money(amount[i])}"
        for lim in THRESHOLDS:
            if lim - 1000 <= amount[i] < lim:
                hits[i]["structuring"] = f"Сумма {money(amount[i])} ниже порога {money(lim)}"
    for idx in by_s.values():
        st_i = [i for i in idx if "structuring" in hits[i]]
        if len(st_i) >= 3:
            for i in st_i:
                hits[i]["burst"] = f"Серия из {len(st_i)} переводов у круглого порога"
        vals = amount[idx]
        for pos, i in enumerate(idx):
            if len(idx) >= 4:
                med = float(np.median(np.delete(vals, pos)))
                if med > 0 and amount[i] > 4 * med:
                    hits[i]["amount_spike"] = f"Сумма {money(amount[i])} в {amount[i]/med:.1f}x выше обычной"
            prev = idx[:pos]
            if prev and "unknown" not in (city[i], city[prev[-1]]) and city[i].lower() != city[prev[-1]].lower() and ts[i] - ts[prev[-1]] < 10800:
                hits[i]["impossible_travel"] = f"Смена города {city[prev[-1]]} -> {city[i]} за {(ts[i]-ts[prev[-1]])/60:.0f} мин"
            if len(prev) >= 3 and hour[i] < 5 and channel[i] in ("atm", "web"):
                us, cnt = Counter(channel[j] for j in prev).most_common(1)[0]
                if us != channel[i] and cnt / len(prev) >= 0.6:
                    hits[i]["channel_switch"] = f"Ночью канал {channel[i]} вместо {us}"
        l = 0
        for r in range(len(idx)):
            while ts[idx[r]] - ts[idx[l]] > 900:
                l += 1
            if r - l + 1 >= 4:
                for j in idx[l:r+1]:
                    hits[j]["burst"] = f"{r-l+1} переводов за {max(1.0,(ts[idx[r]]-ts[idx[l]])/60):.0f} мин"
        l = 0
        for r in range(len(idx)):
            while ts[idx[r]] - ts[idx[l]] > 3600:
                l += 1
            win = idx[l:r+1]
            recs = {receiver[j] for j in win}
            if len(recs) >= 6:
                tot = amount[win].sum()
                for j in win:
                    hits[j]["fan_out"] = f"Массовый веер: разослано {money(tot)} на {len(recs)} счетов за час"
    for idx in by_r.values():
        l = 0
        for r in range(len(idx)):
            while ts[idx[r]] - ts[idx[l]] > 86400:
                l += 1
            win = idx[l:r+1]
            snds = {sender[j] for j in win}
            if len(snds) >= 6:
                tot = amount[win].sum()
                for j in win:
                    hits[j]["fan_in"] = f"Счёт-сборщик получил {money(tot)} от {len(snds)} отправителей"
    for acc in set(by_s) & set(by_r):
        inc = [i for i in by_r[acc] if sender[i] != acc]
        out = [i for i in by_s[acc] if receiver[i] != acc]
        for o in out:
            ins = [i for i in inc if 0 < ts[o] - ts[i] <= 3600]
            if not ins:
                continue
            st = ts[ins[0]]
            outs = [j for j in out if st < ts[j] <= ts[o]]
            inf, outf = amount[ins].sum(), amount[outs].sum()
            if inf > 0 and 0.75 <= outf / inf <= 1.25:
                mins = max(1.0, (ts[o] - st) / 60)
                for j in outs:
                    hits[j]["transit_out"] = f"Транзит: получено {money(inf)}, за {mins:.0f} мин ушло {money(outf)}"
                for j in ins:
                    hits[j]["transit_in"] = f"Транзитный счёт за {mins:.0f} мин переслал {money(outf)}"
    def cyc(path, vis):
        f, l = path[0], path[-1]
        for j in by_s.get(receiver[l], []):
            if ts[j] <= ts[l] or ts[j] - ts[f] > 86400 or not (0.7 * amount[l] <= amount[j] <= 1.3 * amount[l]):
                continue
            if receiver[j] == sender[f] and len(path) >= 2:
                c = path + [j]
                rt = " -> ".join([sender[k] for k in c] + [sender[f]])
                for k in c:
                    hits[k]["cycle"] = f"Цикл по кругу {rt}"
            elif receiver[j] not in vis and len(path) < 4:
                cyc(path + [j], vis | {receiver[j]})
    for i in range(n):
        if sender[i] != receiver[i]:
            cyc([i], {sender[i], receiver[i]})
    return hits
def _ml_percentile(df: pd.DataFrame) -> np.ndarray:
    ord_df = df.sort_values("timestamp", kind="stable")
    gap = ord_df.groupby("sender_account")["timestamp"].diff().dt.total_seconds()
    med = df.groupby("sender_account")["amount"].transform("median")
    ang = 2 * np.pi * (df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60) / 24
    feat = pd.DataFrame({"a": np.log1p(df["amount"]), "b": np.log1p(df["amount"]/med.replace(0,1)), "c": np.sin(ang), "d": np.cos(ang), "e": np.log1p(df["sender_account_age_days"]), "f": np.log1p(gap.reindex(df.index).fillna(2592000))})
    m = IsolationForest(n_estimators=200, random_state=42).fit(feat)
    return pd.Series(-m.score_samples(feat)).rank(pct=True).to_numpy()
def analyze(df: pd.DataFrame):
    tx = df.reset_index(drop=True).copy()
    hits = _apply_rules(tx)
    pct = _ml_percentile(tx)
    mlp = np.clip((pct - 0.90) / 0.10, 0, 1) * ML_MAX_POINTS
    scores, reasons, rules = [], [], []
    for i in range(len(tx)):
        w = [(WEIGHTS[k], t) for k, t in hits[i].items()]
        sc = int(min(100, round(sum(x for x, _ in w) + mlp[i])))
        if mlp[i] >= 5:
            w.append((mlp[i], f"ML-модель: операция атипичнее {pct[i]:.0%} переводов"))
        w.sort(key=lambda item: -item[0])
        scores.append(sc)
        reasons.append("; ".join(t for _, t in w[:3]) or "Явные признаки риска не обнаружены")
        rules.append(",".join(hits[i]))
    tx["risk_score"] = scores
    tx["risk_level"] = [risk_level(s) for s in scores]
    tx["reasons"] = reasons
    tx["rules"] = rules
    data = defaultdict(lambda: {"out_count":0,"in_count":0,"out_amount":0.0,"in_amount":0.0,"base":0,"rules":set(),"suspicious":set(),"age":np.nan})
    for i, r in enumerate(tx.itertuples(index=False)):
        s, rec = data[r.sender_account], data[r.receiver_account]
        s["out_count"]+=1; s["out_amount"]+=r.amount; s["base"]=max(s["base"],r.risk_score); s["rules"]|=set(hits[i]) - {"fan_in", "transit_in"}; s["age"]=np.nanmin([s["age"],r.sender_account_age_days])
        sh = set(hits[i]) & RECEIVER_RULES
        rec["in_count"]+=1; rec["in_amount"]+=r.amount; rec["base"]=max(rec["base"],min(100,sum(WEIGHTS[k] for k in sh))); rec["rules"]|=sh
        if r.risk_score >= 70:
            s["suspicious"].add(r.transaction_id)
            if sh: rec["suspicious"].add(r.transaction_id)
    recs = [{"account": a, "risk_score": int(min(100, d["base"]+min(15,5*max(0,len(d["rules"])-1))+min(10,2*max(0,len(d["suspicious"])-1)))), "risk_level": risk_level(int(min(100, d["base"]+min(15,5*max(0,len(d["rules"])-1))+min(10,2*max(0,len(d["suspicious"])-1))))), "out_count": d["out_count"], "in_count": d["in_count"], "out_amount": d["out_amount"], "in_amount": d["in_amount"], "suspicious_count": len(d["suspicious"]), "age_days": d["age"], "rules": ", ".join(sorted(RULE_TITLES[k] for k in d["rules"]))} for a, d in data.items()]
    accs = pd.DataFrame(recs).sort_values(["risk_score", "account"], ascending=[False, True]).reset_index(drop=True)
    return tx, accs
def results_csv(tx: pd.DataFrame) -> bytes:
    return tx[["transaction_id", "risk_score"]].to_csv(index=False).encode("utf-8")
def save_results(tx: pd.DataFrame, path: Path) -> None:
    Path(path).write_bytes(results_csv(tx))
if __name__ == "__main__":
    r_tx, _ = analyze(load_transactions(sys.argv[1] if len(sys.argv) > 1 else "transactions.csv"))
    save_results(r_tx, Path(__file__).parent / "results.csv")
    print(f"ГОТОВО! Подозрительных (>=70): {(r_tx.risk_score >= 70).sum()} из {len(r_tx)}")
