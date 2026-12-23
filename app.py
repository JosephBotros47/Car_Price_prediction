"""Run with python -m streamlit run app.py"""
from base64 import b64encode
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen
from math import ceil, floor, isfinite
import json
import streamlit as st

# Exact fitted Lasso weights from car_prediction_model.pkl, in feature_names_in_ order.
# No runtime deserialization or scikit-learn version dependency.
FUEL = {"Petrol": 0, "Diesel": 1, "CNG": 2}
SELLER = {"Dealer": 0, "Individual": 1}
GEAR = {"Manual": 0, "Automatic": 1}
WEIGHTS = (0.4428980258571321, 0.47473675255766495, -3.584058147940851e-06,
           1.162954496806775, -0.5570141412944555, 0.41950842239678215, -0.0)


def predict(year, price, km, fuel, seller, gear, owners):
    row = (year, price, km, FUEL[fuel], SELLER[seller], GEAR[gear], owners)
    return sum(x * w for x, w in zip(row, WEIGHTS)) - 890.7467735084247


LAKH = 100_000
ARABIC = str.maketrans("0123456789,.%", "٠١٢٣٤٥٦٧٨٩٬٫٪")


def amount(number):
    return f"{number:,.0f}".translate(ARABIC)


def parse_price(raw):
    digits = raw.strip().replace("٬", "").replace(",", "").replace(" ", "")
    if digits.isdecimal() and len(digits) <= 10:
        return int(digits)
    return 0


STYLE = """
<style>
.stApp, [data-testid=stHeader]{background:#f6f3eb;color:#282c2b;color-scheme:light}
.stMainBlockContainer{max-width:1140px;padding:3.6rem 5% 3rem}
.brand,.line,.kicker{display:flex;align-items:center;justify-content:space-between}
.brand{border-bottom:1px solid #d8d5cc;padding-bottom:14px;font:italic bold 26px Georgia}
.brand small,.kicker{font:600 10px Arial;letter-spacing:2px;text-transform:uppercase}
.brand small{color:#696b65}
.title{font:normal clamp(36px,5vw,60px)/1.1 Georgia;letter-spacing:-2px;margin:16px 0 8px}
.title i{color:#717570}
.note,.stApp [data-testid=stCaptionContainer] p{color:#676b65;font-size:14px}
.note{margin-bottom:12px}
.st-key-details{background:#fffefa;border:1px solid #dfdcd3;border-radius:22px;padding:24px}
.stApp label p,.stApp [data-testid=stExpander] summary p{color:#353934;font-weight:500}
.stApp [data-baseweb=select]>div,.stApp [data-baseweb=input],.stApp input,
.stApp [data-testid=stNumberInput] button,.stApp [data-baseweb=base-input]{
background:#f5f4ef!important;color:#282c2b!important;-webkit-text-fill-color:#282c2b}
.stApp [data-baseweb=select]>div,.stApp [data-baseweb=input]{border:1px solid #e2e0d8;border-radius:10px}
.stApp [data-baseweb=select] svg{fill:#343934}
.sheet{background:linear-gradient(150deg,#464b4c,#272b2d 80%);color:#fffaf0;border-radius:22px;padding:26px}
.sheet .kicker,.sheet .unit{color:#d1d3cd}
.unit{font:14px/1.5 Arial}
.price{font:normal clamp(34px,5vw,58px)/1.35 Arial;letter-spacing:0;text-align:right;direction:ltr;overflow-wrap:anywhere;margin-top:8px}
.line{padding:12px 0;border-top:1px solid #ffffff30;font-size:14px;gap:8px}
.line span{color:#c7cbc9}
.sheet img{display:block;width:100%;margin:10px auto 18px}
.stApp [data-testid=stBaseButton-secondary],.stApp [data-testid=stBaseButton-secondary] p{
background:#edeae1;color:#333734;border-color:#d8d5cc}
.stApp [data-testid=stExpander] details{background:#fffefa;border-color:#dedbd3}
@media(max-width:650px){.stMainBlockContainer{padding:3.6rem 16px 2rem}.st-key-details,.sheet{padding:18px}.brand small{letter-spacing:1px}}
</style>"""

# Original side profile, drawn inline so the estimator also works offline.
CAR = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 178" role="img" aria-label="Silver coupe">
<defs>
<linearGradient id="body" x2="0" y2="1">
<stop stop-color="#fffff6"/><stop offset=".38" stop-color="#b2b7b6"/>
<stop offset=".48" stop-color="#f3f2e9"/><stop offset=".72" stop-color="#919698"/>
<stop offset=".94" stop-color="#555b5e"/><stop offset="1" stop-color="#b8bab4"/>
</linearGradient>
<linearGradient id="glass" x2=".6" y2="1"><stop stop-color="#808789"/><stop offset="1" stop-color="#20262a"/></linearGradient>
<g id="wheel"><circle r="38" fill="#171a1d"/><circle r="28" fill="#34393c" stroke="#bfc0b9" stroke-width="3"/>
""" + ''.join(f'<path d="M-4 0L-2-26H3L5 0Z" fill="url(#body)" transform="rotate({i*36})"/>' for i in range(10)) + """
<circle r="7" fill="#575c5f" stroke="#dedcd4" stroke-width="2"/></g></defs>
<ellipse cx="260" cy="150" rx="241" ry="8" fill="#171a1e" opacity=".65"/>
<path fill="url(#body)" d="M18 111L25 81 17 71 87 64Q139 42 177 30Q213 18 274 27Q304 32 368 71Q451 77 484 95L498 111 501 132 472 138H454A45 45 0 1 0 369 138H154A45 45 0 1 0 69 138L24 130Z"/>
<path fill="url(#glass)" d="M105 67Q160 39 190 34L177 67ZM192 67L201 33Q243 27 274 34Q300 40 349 70Z"/>
<path d="M283 37L327 69H347Z" fill="#9ba1a1"/>
<path fill="none" stroke="#444b4d" stroke-width="1.4" d="M188 69Q178 89 197 129L327 127Q343 101 336 74M155 131L359 128"/>
<path d="M158 104L354 85 321 105 209 116Z" fill="#fcfaf2" opacity=".26"/>
<path d="M309 68Q306 53 331 61L337 71H313Z" fill="#676e70"/>
<path d="M199 82h22" stroke="#505659" stroke-width="4" stroke-linecap="round"/>
<path d="M22 80L75 82 56 89H25Z" fill="#8c4941"/>
<path d="M435 86L483 96 489 105 457 100Z" fill="#fff8df"/>
<path d="M466 116L498 112 500 127 481 127Z" fill="#262b2d"/>
<use href="#wheel" x="111" y="117"/><use href="#wheel" x="411" y="117"/>
</svg>"""


@st.cache_data(ttl=3600, show_spinner=False)
def exchange_rate():
    try:
        with urlopen("https://open.er-api.com/v6/latest/INR", timeout=3) as response:
            data = json.load(response)
        rate = float(data["rates"]["EGP"])
        if data["base_code"] != "INR" or not isfinite(rate) or rate <= 0:
            raise ValueError("Invalid exchange rate")
        date = datetime.fromtimestamp(data["time_last_update_unix"], timezone.utc)
        return rate, date.strftime("%d/%m/%Y"), False
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        # Wise INR to EGP reference, 23 December 2026.
        return 0.580001, "23/12/2026", True


def reset():
    for key in ("year", "price", "km", "fuel", "seller", "gear", "owners"):
        st.session_state.pop(key, None)


def main():
    st.set_page_config(page_title="Motora | Car price estimator", layout="wide")
    st.html(STYLE)
    st.html("""<div class="brand">Motora<small>Car price prediction</small></div>
    <div class="title">Estimate your car’s <i>resale value.</i></div>
    <div class="note">Change a detail to update the estimate. The model covers years 2003–2018.</div>""")
    rate, date, fallback = exchange_rate()
    scale = LAKH * rate
    low, high = ceil(0.32 * scale), floor(92.60 * scale)
    left, right = st.columns([1.16, 1], gap="medium")
    with left, st.container(key="details"):
        st.html('<div class="kicker">Vehicle details</div>')
        a, b = st.columns(2)
        year = a.selectbox("Model year", range(2018, 2002, -1), index=3, key="year")
        raw = b.text_input("سعر الزيرو (ج.م)", amount(8.5 * scale), key="price", max_chars=18)
        egp = parse_price(raw)
        price = egp / scale
        km = st.number_input("Mileage (km)", 500, 500000, 32000, 500, key="km")
        a, b = st.columns(2)
        fuel = a.selectbox("Fuel type", list(FUEL), key="fuel")
        gear = b.selectbox("Transmission", list(GEAR), key="gear")
        seller = a.selectbox("Seller", list(SELLER), key="seller")
        owners = b.selectbox("Previous owners", [0, 1, 2, 3], key="owners")
        st.caption(f"أدخل السعر بالجنيه المصري من {amount(low)} إلى {amount(high)} من غير كسور.")
        st.button("Reset to example", on_click=reset, width="stretch")
    with right:
        if not low <= egp <= high:
            st.error(f"أدخل سعرًا صحيحًا بين {amount(low)} و{amount(high)} جنيه مصري.")
            st.stop()
        value = predict(year, price, km, fuel, seller, gear, owners)
        valid = value * scale >= 0.5
        result = amount(value * scale) if valid else "—"
        unit = "جنيه مصري" if valid else "تعذّر تقدير السعر بهذه البيانات"
        ratio = f"{100 * value / price:.1f}%".translate(ARABIC) if valid else "—"
        st.html(f"""<div class="sheet" dir="rtl"><div class="kicker" style="letter-spacing:0;font-size:16px">سعر إعادة البيع المتوقع</div>
        <div class="price">{result}</div><div class="unit">{unit}</div><img alt="Silver coupe" src="data:image/svg+xml;base64,{b64encode(CAR.encode()).decode()}">
        <div class="line"><span>سعر الزيرو</span>{amount(egp)} ج.م</div>
        <div class="line"><span>المسافة</span>{amount(km)} كم</div>
        <div class="line"><span>نسبة السعر للزيرو</span>{ratio}</div></div>""")
        if not valid:
            st.warning("The model returned a non-positive or near-zero price. Check the inputs.")
        elif value > price:
            st.warning("The estimate exceeds the new price. Treat this result with caution.")
        st.caption("التقدير مبني على بيانات هندية تاريخية وقد يختلف عن سعر السوق المصري.")
    source = ("سعر احتياطي لتعذّر الاتصال · [Wise](https://wise.com/in/currency-converter/inr-to-egp-rate/history)"
              if fallback else "[Rates By Exchange Rate API](https://www.exchangerate-api.com)")
    st.caption(f"١ روبية هندية = {rate:.6f} جنيه مصري · {date.translate(ARABIC)} · {source}".replace(f"{rate:.6f}", f"{rate:.6f}".translate(ARABIC)))
    with st.expander("Model performance & data"):
        st.write("Lasso regression · α = 0.1 · 240 training records · 61 test records")
        st.write(f"Test R² = 0.858  ·  RMSE ≈ {amount(1.6156436117415014 * scale)} EGP  ·  MSE = 2.610 lakh²")
        st.caption("الرسوم الأصلية بوحدة اللاك الهندي، وكل لاك يساوي ١٠٠٬٠٠٠ روبية.")
        st.caption("Previous owners has zero weight in this model. Only two records use CNG. The dataset contains no examples with exactly two previous owners.")
        folder = Path(__file__).resolve().parent
        for name, caption in [("car_price_evaluation.webp", "Notebook evaluation. The lower-right chart duplicates R². Use the MSE above."),
                              ("Numeric data Correlation Heat map.webp", "Correlations between numeric features")]:
            if (folder / name).is_file():
                st.image(str(folder / name), caption=caption)


if __name__ == "__main__":
    main()
