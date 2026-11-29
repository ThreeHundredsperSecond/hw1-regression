"""Прогноз цены авто и разбор экспериментов из ноутбука."""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from inference import load_model, predict_prices


ROOT = Path(__file__).resolve().parent
ACCENT = "#087E73"
PRICE_UNIT = "автобаксы"

st.set_page_config(page_title="Оценка автомобиля", page_icon="🚗", layout="wide")


@st.cache_resource
def get_model():
    return load_model(ROOT / "model.pickle")


@st.cache_data
def get_eda():
    summary = json.loads((ROOT / "eda_summary.json").read_text(encoding="utf-8"))
    details = json.loads((ROOT / "eda_details.json").read_text(encoding="utf-8"))
    return summary | details


def format_price(value):
    """Форматируем цену для карточки."""
    return f"{value:,.0f}".replace(",", " ") + f" {PRICE_UNIT}"


def show_prediction():
    """Показываем прогноз для загруженного CSV или примера."""
    st.subheader("Прогноз цены")
    example = (ROOT / "example.csv").read_bytes()
    upload = st.file_uploader("Загрузите CSV с объявлениями", type="csv")
    left, right = st.columns(2)
    demo = left.checkbox("Показать прогноз на примере", value=True)
    right.download_button("Скачать пример CSV", example, "example.csv", "text/csv")
    st.caption("Столбец selling_price можно оставить в CSV. Прогноз строится по характеристикам автомобиля.")

    if upload is None and not demo:
        return
    #загруженный csv имеет приоритет над примером
    try:
        data = pd.read_csv(upload if upload is not None else ROOT / "example.csv", encoding="utf-8-sig")
        prices = predict_prices(data, get_model())
    except (ValueError, OverflowError, UnicodeError) as error:
        st.error(f"Не удалось обработать CSV. {error}")
        return

    #в таблице оставляем главное, в выгрузке сохраняем все колонки
    results = data.loc[:, ["name", "year", "km_driven"]].assign(predicted_price=prices.round(2))
    left, right = st.columns(2)
    left.metric("Объявлений", f"{len(results):,}".replace(",", " "))
    right.metric("Медиана прогноза" if len(results) > 1 else "Прогноз", format_price(results["predicted_price"].median()))
    st.dataframe(
        results,
        hide_index=True,
        column_config={
            "name": "Автомобиль",
            "year": st.column_config.NumberColumn("Год", format="%d"),
            "km_driven": st.column_config.NumberColumn("Пробег, км", format="%,d"),
            "predicted_price": st.column_config.NumberColumn(f"Прогноз, {PRICE_UNIT}", format="%,.0f"),
        },
    )
    st.download_button(
        "Скачать прогнозы",
        data.assign(predicted_price=prices.round(2)).to_csv(index=False).encode("utf-8-sig"),
        "predictions.csv",
        "text/csv",
    )


def show_price_distribution(stats):
    """Сравниваем цену до и после логарифма."""
    st.subheader("Почему взяли логарифм цены")
    scale = st.radio(
        "Что на оси X", ["Исходная цена", "Логарифм цены"], horizontal=True, label_visibility="collapsed",
    )
    #строим две разные гистограммы, логарифм применяем к самой цене
    log_price = scale == "Логарифм цены"
    hist = pd.DataFrame(stats["price_log_histogram" if log_price else "price_raw_histogram"])
    axis_title = "log1p(цена)" if log_price else f"Цена, {PRICE_UNIT}"
    tick_format = ".1f" if log_price else "~s"
    tooltip_format = ".2f" if log_price else ",.0f"
    chart = alt.Chart(hist).mark_bar(color=ACCENT).encode(
        x=alt.X("left:Q", scale=alt.Scale(zero=not log_price), axis=alt.Axis(format=tick_format), title=axis_title),
        x2="right:Q",
        y=alt.Y("count:Q", title="Объявления"),
        tooltip=[
            alt.Tooltip("left:Q", title="От", format=tooltip_format),
            alt.Tooltip("right:Q", title="До", format=tooltip_format),
            alt.Tooltip("count:Q", title="Объявления"),
        ],
    ).properties(height=300)
    st.altair_chart(chart)
    st.caption(
        "У исходных цен длинный правый хвост. Попробовали обучить Ridge на log1p(цена) "
        "с теми же признаками, и MSE на тесте снизилась с 93.22 до 42.18 млрд."
    )


def show_price_by_year(stats):
    """Показываем медианную цену по годам выпуска."""
    st.subheader("Как меняется цена с годом выпуска")
    #оставляем годы, где достаточно объявлений для сравнения медиан
    years = pd.DataFrame(stats["price_by_year"])
    chart = alt.Chart(years).mark_line(point=True, color=ACCENT).encode(
        x=alt.X("year:Q", title="Год выпуска", scale=alt.Scale(zero=False), axis=alt.Axis(format="d")),
        y=alt.Y("median:Q", title=f"Медианная цена, {PRICE_UNIT}", axis=alt.Axis(format="~s")),
        tooltip=[
            alt.Tooltip("year:Q", title="Год", format="d"),
            alt.Tooltip("median:Q", title=f"Медиана, {PRICE_UNIT}", format=",.0f"),
            alt.Tooltip("count:Q", title="Объявления"),
        ],
    ).properties(height=300)
    st.altair_chart(chart)
    st.caption(
        "У более свежих машин медианная цена обычно выше, но растёт неравномерно. "
        "Поэтому добавили (год − 2010)². На графике годы с 10 и более объявлениями."
    )


def show_model_families(stats):
    """Показываем частые семейства внутри одной марки."""
    st.subheader("Что дают первые два слова названия")
    by_make = stats["families_by_make"]
    make = st.selectbox("Марка", list(by_make))
    #считаем объявления по семействам до объединения редких категорий
    families = pd.DataFrame(by_make[make])
    chart = alt.Chart(families).mark_bar(color="#C97A32").encode(
        x=alt.X("count:Q", title="Объявления"),
        y=alt.Y("family:N", title=None, sort="-x"),
        tooltip=[alt.Tooltip("family:N", title="Семейство"), alt.Tooltip("count:Q", title="Объявления")],
    ).properties(height=260)
    st.altair_chart(chart)
    st.caption(
        "По первому слову Maruti Swift и Maruti Alto попали бы в одну марку. "
        "Два слова дают более подробный признак для one-hot. После добавления семейства "
        "средний R² на фолдах вырос с 0.729 до 0.773. Показаны до восьми самых частых семейств марки."
    )


def show_experiment_comparison():
    """Собираем результаты экспериментов из ноутбука в одну таблицу."""
    st.subheader("Как выбрали итоговую модель")
    #метрики из заданий 13, 23 и 24
    comparison = pd.DataFrame(
        [
            ("Линейная регрессия", None, 0.5993, 230.32),
            ("Ridge + one-hot", 0.7108, 0.7845, 123.87),
            ("+ мощность на литр и квадрат года", 0.7292, 0.7923, 119.40),
            ("+ семейство авто", 0.7727, 0.8378, 93.22),
            ("+ логарифм цены", 0.9048, 0.9266, 42.18),
        ],
        columns=["Эксперимент", "R² на фолдах", "R² на тесте", "MSE на тесте, млрд"],
    )
    st.dataframe(
        comparison,
        hide_index=True,
        column_config={
            "R² на фолдах": st.column_config.NumberColumn(format="%.4f"),
            "R² на тесте": st.column_config.NumberColumn(format="%.4f"),
            "MSE на тесте, млрд": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def show_eda():
    """Связываем графики train с решениями по модели."""
    stats = get_eda()
    left, right = st.columns(2)
    left.metric("Объявлений в train", f"{stats['rows']:,}".replace(",", " "))
    right.metric("Медианная цена в train", format_price(stats["median_price"]))
    st.caption("Автобаксы — условное название исходной единицы цены в датасете.")
    left, right = st.columns(2)
    with left:
        show_price_distribution(stats)
    with right:
        show_price_by_year(stats)
    show_model_families(stats)
    show_experiment_comparison()


def show_coefficients():
    """Показываем веса Ridge и их эффект на цену."""
    model = get_model()["model"].regressor_
    feature_names = model.named_steps["family"].get_feature_names_out()
    weights = pd.DataFrame({"feature": feature_names, "weight": model.named_steps["model"].coef_})
    weights["feature"] = weights["feature"].str.replace(r"^(family__model_family_|remainder__)", "", regex=True)
    #возвращаем коэффициенты к единицам признаков до z-стандартизации
    weights["raw_weight"] = weights["weight"] / model.named_steps["scale"].scale_
    st.subheader("Коэффициенты Ridge")
    nonzero = weights.loc[weights["weight"].ne(0)]
    st.caption(
        f"Ненулевых коэффициентов {len(nonzero)} из {len(weights)}. "
        "Порядок сверху вниз по модулю стандартизованного веса. Знак сохраняем."
    )
    mode = st.radio("Шкала графика", ["Веса Ridge", "Эффект в автобаксах"], horizontal=True)
    in_money = mode == "Эффект в автобаксах"
    base_price = int(get_eda()["median_price"])
    if in_money:
        base_price = st.number_input(
            f"Базовый прогноз, {PRICE_UNIT}", min_value=0, value=base_price, step=10000,
            help="По умолчанию используется медианная цена в train.",
        )
    top = st.slider("Сколько признаков показать", 5, len(nonzero), 10)
    #ранжируем по модулю, а в столбцах оставляем плюс или минус
    selected = nonzero.loc[nonzero["weight"].abs().nlargest(top).index].copy()
    if in_money:
        #возвращаем log1p прогноза к цене и вычитаем базовый прогноз
        selected["price_change"] = (base_price + 1) * np.expm1(selected["raw_weight"])
    chart_value = "price_change" if in_money else "weight"
    chart_title = f"Изменение цены за шаг +1, {PRICE_UNIT}" if in_money else "Стандартизованный вес Ridge"
    tooltip_format = "+,.2f" if in_money else "+.4f"
    selected["direction"] = selected["weight"].ge(0).map({True: "Положительный", False: "Отрицательный"})
    chart = alt.Chart(selected).mark_bar().encode(
        x=alt.X(f"{chart_value}:Q", title=chart_title),
        y=alt.Y("feature:N", sort=selected["feature"].tolist(), title=None),
        color=alt.Color(
            "direction:N",
            scale=alt.Scale(domain=["Положительный", "Отрицательный"], range=[ACCENT, "#C35449"]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Признак"),
            alt.Tooltip(f"{chart_value}:Q", title=chart_title, format=tooltip_format),
            alt.Tooltip("raw_weight:Q", title="Вес до стандартизации X", format="+.5f"),
        ],
    ).properties(height=max(240, 23 * top))
    st.altair_chart(chart)
    if in_money:
        st.caption(
            "Шаг по признаку +1 в исходных единицах или с 0 до 1 для one-hot. "
            "Остальные входы Ridge фиксированы, в том числе производные признаки вроде квадрата года."
        )
        with st.expander("Как пересчитали веса в автобаксы"):
            st.write(
                "Делим вес Ridge на масштаб признака из StandardScaler. "
                "Затем переводим разницу из log1p в деньги при выбранной базовой цене."
            )
            st.code("вес_до_z = вес_ridge / scale\nразница_в_цене = (базовая_цена + 1) * expm1(вес_до_z)", language="text")
    else:
        st.caption("Веса относятся к z-стандартизованным признакам и цели в масштабе log1p(цена).")


#streamlit собирает вкладки при каждом запуске скрипта
st.title("Оценка стоимости автомобиля")
st.write("Прогноз цены подержанного автомобиля по данным объявления.")

prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные train", "Веса модели"])
with prediction_tab:
    show_prediction()
with eda_tab:
    show_eda()
with weights_tab:
    show_coefficients()
