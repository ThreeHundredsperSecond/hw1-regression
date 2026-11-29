"""Prepare raw listings and predict with the fitted notebook model."""

from pathlib import Path
import pickle
import re
import warnings

import numpy as np
import pandas as pd


RAW_COLUMNS = (
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
)
REQUIRED_COLUMNS = ("name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner")
NUMBER = r"\d+(?:\.\d+)?"
RPM_NUMBER = r"\d+(?:,\d{3})*"
RPM_RANGE = rf"({RPM_NUMBER})(?:\s*[-–—~]\s*({RPM_NUMBER}))?"
NM_UNIT = r"n[\s·.-]*m\b"
KGM_UNIT = r"kgf?[\s·.-]*m\b"


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan

    value = str(value).strip().lower()
    in_nm = re.search(rf"({NUMBER})\s*{NM_UNIT}", value)
    in_kgm = re.search(rf"({NUMBER})\s*{KGM_UNIT}", value)
    leading = re.match(NUMBER, value)
    if in_nm:
        torque = float(in_nm[1])
    elif in_kgm:
        torque = float(in_kgm[1]) * 9.80665
    elif leading:
        torque = float(leading[0])
        if re.search(KGM_UNIT, value):
            torque *= 9.80665
    else:
        torque = np.nan

    rpm = re.search(rf"(?:@|\bat\b|/)\s*{RPM_RANGE}", value)
    if not rpm:
        rpm = re.search(rf"\s+{RPM_RANGE}\s*r\.?p\.?m\b", value)
    if not rpm:
        return torque, np.nan

    limits = [float(part.replace(",", "")) for part in rpm.groups() if part]
    return torque, sum(limits) / len(limits)


def prepare_features(data, bundle):
    if data.empty:
        raise ValueError("В CSV нет объявлений.")
    missing = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))

    frame = data.reindex(columns=RAW_COLUMNS).copy()
    for column in ("name", "fuel", "seller_type", "transmission", "owner"):
        values = frame[column].astype("string").str.strip()
        if (values.isna() | values.eq("")).any():
            raise ValueError(f"Заполните столбец {column} в каждой строке.")
        frame[column] = values.astype(object)

    for column in ("year", "km_driven"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if not np.isfinite(frame[column]).all() or frame[column].lt(0).any():
            raise ValueError(f"В столбце {column} нужны конечные неотрицательные числа.")

    for column in ("mileage", "engine", "max_power"):
        values = frame[column].astype("string").str.extract(rf"^\s*({NUMBER})", expand=False)
        frame[column] = pd.to_numeric(values, errors="coerce").astype(float)

    frame[["torque", "max_torque_rpm"]] = pd.DataFrame(
        frame["torque"].map(parse_torque).tolist(),
        index=frame.index,
        columns=["torque", "max_torque_rpm"],
        dtype=float,
    )
    frame["seats"] = pd.to_numeric(frame["seats"], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(bundle["medians"])
    frame[["engine", "seats"]] = frame[["engine", "seats"]].astype(int)
    if frame["engine"].le(0).any():
        raise ValueError("Объём двигателя должен быть больше нуля.")

    names = frame["name"]
    frame["name"] = names.str.split(n=1).str[0]
    encoder = bundle["encoder"]
    #Неизвестные категории обрабатывает обученный one-hot.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories in columns.*", category=UserWarning)
        encoded = encoder.transform(frame)
    features = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(), index=frame.index)
    features["power_per_liter"] = features["max_power"] / (features["engine"] / 1000)
    features["year_squared"] = (features["year"] - 2010) ** 2
    features["model_family"] = names.str.split(n=2).str[:2].str.join(" ")
    return features


def predict_prices(data, bundle):
    return bundle["model"].predict(prepare_features(data, bundle))


def load_model(path):
    with Path(path).open("rb") as model_file:
        return pickle.load(model_file)
