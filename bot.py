import html
import json
import os
from datetime import datetime, timezone, timedelta

import ccxt
import numpy as np
import pandas as pd
import requests
from google import genai
from google.genai import types

# ==========================================
# 기본 전략 & 자금 관리 설정값 (원하는 대로 튜닝 가능)
# ==========================================
SYMBOL = "BTC/USDT:USDT"          # CCXT 기준 WOO X 비트코인 무기한 선물 심볼
RAW_WOO_SYMBOL = "PERP_BTC_USDT"  # WOO X 원본 심볼 (파생 데이터 백업 조회용)
MIN_CONFIDENCE = 75               # 알림 발송 최소 AI 신뢰도 점수 (0~100)
MIN_RR = 1.8                      # 알림 발송 최소 손익비 (Risk:Reward)

# 수익 극대화 자금 관리 세팅 (격리 마진 기준)
BASE_MARGIN_PCT = 10.0            # 기본 투입 비중 (총 선물 시드의 10%)
HIGH_CONF_MARGIN_PCT = 15.0       # A+ 타점(신뢰도 85점 이상) 투입 비중 (15%)
RISK_PER_TRADE_PCT = 2.0          # 1회 손절 시 총 시드 대비 목표 손실 한도 (2.0%)
MAX_LEVERAGE = 15                 # 청산·수수료 방어용 최대 레버리지 상한
FEE_BUFFER_PCT = 0.1              # 왕복 수수료 및 슬리피지 여유치 (0.1%)

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
TEST_MODE = os.environ.get("TEST_MODE", "false").lower() == "true"

KST = timezone(timedelta(hours=9))


def calc_indicators(ohlcv: list) -> pd.DataFrame:
    """캔들(OHLCV) 데이터로 5대 핵심 보조지표 계산"""
    df = pd.DataFrame(
        ohlcv, columns=["ts", "open", "high", "low", "close", "volume"]
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    # 1. 추세 지표: EMA 20 / 50 / 200
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    # 2. 모멘텀 지표: RSI (14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # 3. 모멘텀 지표: MACD (12, 26, 9)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # 4. 변동성 지표: 볼린저밴드 (20, 2)
    df["bb_mid"] = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * bb_std
    df["bb_lower"] = df["bb_mid"] - 2 * bb_std
    df["bb_width_pct"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"] * 100

    # 5. 변동성 & 추세 강도: ATR (14) & ADX (14)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = (
        100
        * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean()
        / df["atr"].replace(0, np.nan)
    )
    minus_di = (
        100
        * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean()
        / df["atr"].replace(0, np.nan)
    )
    dx = (
        100
        * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di

    # 6. 거래량 & 당일 VWAP (UTC 0시 초기화)
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma20"].replace(0, np.nan)

    df["utc_date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.date
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    df["pv"] = typical_price * df["volume"]
    df["vwap"] = (
        df.groupby("utc_date")["pv"].cumsum()
        / df.groupby("utc_date")["volume"].cumsum().replace(0, np.nan)
    )

    return df


def fetch_woox_derivatives(exchange: ccxt.Exchange) -> dict:
    """WOO X 비트코인 선물 펀딩비 및 미결제약정(OI) 조회"""
    info = {
        "funding_rate_pct": None,
        "open_interest_btc": None,
        "mark_price": None,
    }

    try:
        fr = exchange.fetch_funding_rate(SYMBOL)
        if fr and fr.get("fundingRate") is not None:
            info["funding_rate_pct"] = round(float(fr["fundingRate"]) * 100, 5)
        if fr and fr.get("markPrice") is not None:
            info["mark_price"] = round(float(fr["markPrice"]), 2)
    except Exception as e:
        print(f"[참고] CCXT 펀딩비 조회 실패(백업 시도): {e}")

    try:
        oi = exchange.fetch_open_interest(SYMBOL)
        if oi and oi.get("openInterestAmount") is not None:
            info["open_interest_btc"] = round(float(oi["openInterestAmount"]), 2)
    except Exception as e:
        print(f"[참고] CCXT OI 조회 실패(백업 시도): {e}")

    if info["funding_rate_pct"] is None or info["open_interest_btc"] is None:
        try:
            resp = requests.get("https://api.woox.io/v3/public/futures", timeout=10)
            if resp.status_code == 200:
                payload = resp.json()
                rows = payload.get("data", {}).get("rows") or payload.get("rows", [])
                for row in rows:
                    if row.get("symbol") == RAW_WOO_SYMBOL:
                        if info["funding_rate_pct"] is None and row.get("est_funding_rate") is not None:
                            info["funding_rate_pct"] = round(float(row["est_funding_rate"]) * 100, 5)
                        if info["open_interest_btc"] is None and row.get("open_interest") is not None:
                            info["open_interest_btc"] = round(float(row["open_interest"]), 2)
                        if info["mark_price"] is None and row.get("mark_price") is not None:
                            info["mark_price"] = round(float(row["mark_price"]), 2)
                        break
        except Exception as e:
            print(f"[참고] WOO X 공개 REST 백업 조회 실패: {e}")

    return info


def summarize_tf(df: pd.DataFrame, name: str) -> dict:
    """확정된 직전 캔들(iloc[-2])과 그 이전 캔들(iloc[-3]) 지표 요약"""
    c = df.iloc[-2]
    p = df.iloc[-3]

    if c["close"] > c["ema20"] > c["ema50"]:
        trend = "강한 상승(정배열)"
    elif c["close"] < c["ema20"] < c["ema50"]:
        trend = "강한 하락(역배열)"
    elif c["close"] > c["ema50"]:
        trend = "완만한 상승/조정"
    else:
        trend = "완만한 하락/반등"

    recent_high = round(float(df["high"].iloc[-21:-1].max()), 1)
    recent_low = round(float(df["low"].iloc[-21:-1].min()), 1)

    return {
        "timeframe": name,
        "trend_structure": trend,
        "close": round(float(c["close"]), 1),
        "open": round(float(c["open"]), 1),
        "high": round(float(c["high"]), 1),
        "low": round(float(c["low"]), 1),
        "ema20": round(float(c["ema20"]), 1),
        "ema50": round(float(c["ema50"]), 1),
        "ema200": round(float(c["ema200"]), 1),
        "vwap": round(float(c["vwap"]), 1),
        "rsi14": round(float(c["rsi"]), 2),
        "prev_rsi14": round(float(p["rsi"]), 2),
        "macd_hist": round(float(c["macd_hist"]), 2),
        "prev_macd_hist": round(float(p["macd_hist"]), 2),
        "adx14": round(float(c["adx"]), 2),
        "plus_di": round(float(c["plus_di"]), 2),
        "minus_di": round(float(c["minus_di"]), 2),
        "atr14": round(float(c["atr"]), 1),
        "bb_upper": round(float(c["bb_upper"]), 1),
        "bb_lower": round(float(c["bb_lower"]), 1),
        "bb_width_pct": round(float(c["bb_width_pct"]), 2),
        "vol_ratio_vs_ma20": round(float(c["vol_ratio"]), 2),
        "recent_20_high": recent_high,
        "recent_20_low": recent_low,
    }


def check_stage1_triggers(df15: pd.DataFrame, df1h: pd.DataFrame) -> list:
    """1단계 로컬 고속 필터: 유의미한 진입 이벤트 검출"""
    c15, p15 = df15.iloc[-2], df15.iloc[-3]
    c1h = df1h.iloc[-2]
    triggers = []

    bull_1h = c1h["close"] > c1h["ema50"] and c1h["ema20"] > c1h["ema50"]
    bear_1h = c1h["close"] < c1h["ema50"] and c1h["ema20"] < c1h["ema50"]
    trending_1h = c1h["adx"] >= 18

    dist_ema20 = abs(c15["close"] - c15["ema20"]) / c15["close"] * 100
    dist_vwap = abs(c15["close"] - c15["vwap"]) / c15["close"] * 100
    near_support_res = (dist_ema20 <= 0.35) or (dist_vwap <= 0.35)

    if trending_1h and bull_1h and near_support_res and (35 <= c15["rsi"] <= 55):
        if c15["macd_hist"] > p15["macd_hist"] or c15["close"] > c15["open"]:
            triggers.append("상승 추세 중 EMA20/VWAP 눌림목 반등 시도")

    if trending_1h and bear_1h and near_support_res and (45 <= c15["rsi"] <= 65):
        if c15["macd_hist"] < p15["macd_hist"] or c15["close"] < c15["open"]:
            triggers.append("하락 추세 중 EMA20/VWAP 되돌림 저항 확인")

    candle_body = abs(c15["close"] - c15["open"])
    if c15["vol_ratio"] >= 1.5 and (
        c15["close"] > c15["bb_upper"]
        or c15["close"] < c15["bb_lower"]
        or candle_body >= c15["atr"] * 1.1
    ):
        triggers.append(f"거래량 급증({c15['vol_ratio']:.2f}배) 동반 변동성 돌파")

    if c15["rsi"] <= 32:
        triggers.append(f"15분봉 RSI 과매도 구간 진입({c15['rsi']:.1f})")
    elif c15["rsi"] >= 68:
        triggers.append(f"15분봉 RSI 과매수 구간 진입({c15['rsi']:.1f})")

    macd_bull_flip = p15["macd_hist"] < 0 and c15["macd_hist"] > 0
    macd_bear_flip = p15["macd_hist"] > 0 and c15["macd_hist"] < 0
    if (macd_bull_flip or macd_bear_flip) and c15["vol_ratio"] >= 1.2:
        direction = "상승" if macd_bull_flip else "하락"
        triggers.append(f"15분봉 MACD 히스토그램 {direction} 전환 + 거래량 유입")

    return triggers


def analyze_with_gemini(market_snapshot: dict) -> dict:
    """2단계 Gemini API 정밀 MTF 분석 + 1·2차 익절 비중 산출"""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    prompt = f"""
당신은 비트코인 무기한 선물 전문 퀀트 트레이더입니다.
아래 제공된 WOO X 거래소의 멀티 타임프레임(4시간봉, 1시간봉, 15분봉) 확정 지표와 파생 데이터를 객관적으로 교차 검증하여 데이 트레이딩 타점과 분할 익절 비중을 판단하세요.

[분석 원칙]
1. 추세 순행 우선: 4시간봉과 1시간봉의 추세(EMA 배열, ADX)가 같은 방향일 때 높은 점수를 주고, 역추세 진입은 보수적으로(신뢰도 65점 이하) 평가하세요.
2. 횡보장 주의: 1시간봉 ADX가 20 미만이면 휩쏘 위험이 크므로 보수적으로 WAIT를 권장하세요.
3. 손절(SL)과 익절(TP) 설계: 반드시 15분봉 ATR(14), 최근 20봉 고점/저점, EMA/VWAP를 기준으로 구체적인 가격 숫자를 제시하고, 손익비(risk_reward)가 1.8 이상 나오지 않는 자리는 WAIT로 판단하세요.
4. 1차·2차 익절 비중(tp1_weight_pct, tp2_weight_pct) 산출 기준 (합계 반드시 100):
   - 4h·1h 추세 완벽 일치 + 1h ADX >= 25 강한 추세: 1차 30~40% / 2차 60~70% (추세 수익 극대화)
   - 일반적인 추세장 (1h ADX 20~25): 1차 50% / 2차 50%
   - 약한 추세(ADX < 20), 역추세 반등, 또는 1차 목표가 부근 강한 저항·지지 존재: 1차 60~70% / 2차 30~40% (수익 조기 확보)
5. WAIT 신호라도 테스트 참고용으로 현재가 기준 가상의 핵심 지지/저항 가격(entry_price, stop_loss_price, tp1_price, tp2_price)을 숫자로 채워주세요.

[실시간 시장 데이터]
{json.dumps(market_snapshot, ensure_ascii=False, indent=2)}

반드시 아래 JSON 형식으로만 응답하세요:
{{
  "signal": "LONG 또는 SHORT 또는 WAIT",
  "confidence": 0에서 100 사이의 정수,
  "market_regime": "현재 장세 한 줄 요약",
  "entry_zone": "추천 진입 가격대 문자열 (예: 94,200 ~ 94,450)",
  "entry_price": 94300.0,
  "stop_loss": "손절가 및 근거 문자열 (예: 93,100 / 15m ATR 1.5배 하단)",
  "stop_loss_price": 93100.0,
  "take_profit_1": "1차 익절가 및 근거 (예: 95,800 / 전고점 저항)",
  "tp1_price": 95800.0,
  "take_profit_2": "2차 익절가 및 근거 (예: 97,200 / 4h 상단 채널)",
  "tp2_price": 97200.0,
  "tp1_weight_pct": 50,
  "tp2_weight_pct": 50,
  "tp_split_reason": "해당 1·2차 익절 비중을 추천한 이유 1줄",
  "risk_reward": 2.1,
  "reasons": ["핵심 진입 근거 1", "핵심 진입 근거 2", "핵심 진입 근거 3"],
  "invalidation_risk": "이 시나리오가 틀렸다고 판단할 핵심 리스크 요인 1줄"
}}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    return json.loads(response.text)


def calc_position_sizing(live_price: float, result: dict) -> dict:
    """손절폭(SL 거리) 기반으로 총 시드 리스크 2% 이내 최적 비중·레버리지 자동 역산"""
    conf = int(result.get("confidence", 0) or 0)
    margin_pct = HIGH_CONF_MARGIN_PCT if conf >= 85 else BASE_MARGIN_PCT

    # 익절 비중 안전 보정 (합계 100% 보장)
    try:
        tp1_w = int(result.get("tp1_weight_pct", 50))
    except (TypeError, ValueError):
        tp1_w = 50
    tp1_w = max(20, min(80, tp1_w))
    tp2_w = 100 - tp1_w

    # 가격 숫자 추출 및 안전 검증
    def safe_float(val, default):
        try:
            v = float(val)
            return v if v > 0 else default
        except (TypeError, ValueError):
            return default

    entry_p = safe_float(result.get("entry_price"), live_price)
    sl_p = safe_float(result.get("stop_loss_price"), 0.0)
    tp1_p = safe_float(result.get("tp1_price"), 0.0)
    tp2_p = safe_float(result.get("tp2_price"), 0.0)

    if sl_p > 0 and abs(entry_p - sl_p) > 0:
        sl_dist_pct = abs(entry_p - sl_p) / entry_p * 100
        effective_sl_pct = sl_dist_pct + FEE_BUFFER_PCT
        raw_lev = RISK_PER_TRADE_PCT / ((margin_pct / 100.0) * effective_sl_pct)
        rec_lev = max(1, min(MAX_LEVERAGE, int(raw_lev)))
        est_loss_seed_pct = round((margin_pct / 100.0) * rec_lev * effective_sl_pct, 2)
    else:
        sl_dist_pct = None
        rec_lev = 5
        est_loss_seed_pct = None

    # 1·2차 익절 비중 반영 가중평균 예상 수익률 (총 시드 대비)
    est_profit_seed_pct = None
    if tp1_p > 0 and tp2_p > 0 and sl_dist_pct is not None:
        tp1_dist = abs(tp1_p - entry_p) / entry_p * 100
        tp2_dist = abs(tp2_p - entry_p) / entry_p * 100
        weighted_tp_pct = (tp1_dist * tp1_w + tp2_dist * tp2_w) / 100.0
        net_tp_pct = max(0.0, weighted_tp_pct - FEE_BUFFER_PCT)
        est_profit_seed_pct = round((margin_pct / 100.0) * rec_lev * net_tp_pct, 2)

    return {
        "margin_pct": margin_pct,
        "leverage": rec_lev,
        "sl_dist_pct": round(sl_dist_pct, 2) if sl_dist_pct is not None else None,
        "est_loss_seed_pct": est_loss_seed_pct,
        "est_profit_seed_pct": est_profit_seed_pct,
        "tp1_w": tp1_w,
        "tp2_w": tp2_w,
    }


def send_telegram(message: str) -> None:
    """텔레그램 봇으로 HTML 포맷 메시지 전송"""
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()
    print("[성공] 텔레그램 알림 발송 완료")


def format_telegram_message(
    snapshot: dict, result: dict, sizing: dict, is_test: bool
) -> str:
    """익절 비중 + 동적 레버리지 포함 텔레그램 리포트 생성"""
    signal = str(result.get("signal", "WAIT")).upper()
    emoji = {"LONG": "🟢", "SHORT": "🔴", "WAIT": "⚪"}.get(signal, "⚪")
    header_tag = "[테스트 실행] " if is_test else ""

    now_kst = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    price = snapshot["live_price"]
    conf = result.get("confidence", 0)
    rr = result.get("risk_reward", 0)
    triggers_text = ", ".join(snapshot["stage1_triggers"]) or "테스트 강제 실행"

    reasons_lines = "\n".join(
        f"  • {html.escape(str(r))}" for r in result.get("reasons", [])
    )

    deriv = snapshot["derivatives"]
    fr_str = (
        f"{deriv['funding_rate_pct']}%"
        if deriv["funding_rate_pct"] is not None
        else "조회 불가"
    )
    oi_str = (
        f"{deriv['open_interest_btc']:,.1f} BTC"
        if deriv["open_interest_btc"] is not None
        else "조회 불가"
    )

    sl_dist_text = (
        f"손절폭 {sizing['sl_dist_pct']}%" if sizing["sl_dist_pct"] is not None else "산출 불가"
    )
    risk_reward_seed_text = (
        f"손절 시 총시드 -{sizing['est_loss_seed_pct']}% / 완익 시 +{sizing['est_profit_seed_pct']}%"
        if sizing["est_loss_seed_pct"] is not None and sizing["est_profit_seed_pct"] is not None
        else f"목표 손실 한도: 총시드 -{RISK_PER_TRADE_PCT}%"
    )

    grade_tag = "A+ 타점" if conf >= 85 else "표준 타점"

    return (
        f"{emoji} <b>{header_tag}WOO X BTC 선물 MTF 분석: {html.escape(signal)}</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"⏰ 시각: {now_kst}\n"
        f"💰 현재가: <b>${price:,.1f}</b>\n"
        f"🎯 AI 신뢰도: <b>{conf}점 / 100점</b> | 손익비: <b>1 : {rr}</b>\n"
        f"📊 장세: {html.escape(str(result.get('market_regime', '-')))}\n"
        f"⚡ 감지 이벤트: {html.escape(triggers_text)}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"💼 <b>추천 비중 &amp; 레버리지 (격리 마진)</b>\n"
        f"• 진입 비중: <b>{sizing['margin_pct']:.0f}%</b> ({grade_tag})\n"
        f"• 추천 레버리지: <b>{sizing['leverage']}배</b> ({sl_dist_text} 기준 역산)\n"
        f"• 예상 영향: {risk_reward_seed_text}\n\n"
        f"📌 <b>매매 시나리오 &amp; 분할 익절</b>\n"
        f"• 진입 구간: <code>{html.escape(str(result.get('entry_zone', '-')))}</code>\n"
        f"• 손절가(SL): <code>{html.escape(str(result.get('stop_loss', '-')))}</code>\n"
        f"• 1차 익절(<b>{sizing['tp1_w']}% 청산</b>): <code>{html.escape(str(result.get('take_profit_1', '-')))}</code>\n"
        f"• 2차 익절(<b>{sizing['tp2_w']}% 청산</b>): <code>{html.escape(str(result.get('take_profit_2', '-')))}</code>\n"
        f"• 비중 근거: {html.escape(str(result.get('tp_split_reason', '-')))}\n"
        f"💡 <i>1차 익절 체결 즉시 남은 물량의 손절가(SL)를 진입가(본절)로 이동하세요.</i>\n\n"
        f"🔎 <b>핵심 근거</b>\n"
        f"{reasons_lines}\n\n"
        f"⚠️ <b>주의/무효화 조건</b>\n"
        f"  • {html.escape(str(result.get('invalidation_risk', '-')))}\n\n"
        f"📈 <b>WOO X 파생 지표</b>\n"
        f"  • 예상 펀딩비: {fr_str} | OI: {oi_str}\n"
        f"  • 15m RSI: {snapshot['tf_15m']['rsi14']} | 1h ADX: {snapshot['tf_1h']['adx14']}"
    )


def main():
    print(f"=== WOO X BTC MTF 알림 봇 시작 (TEST_MODE={TEST_MODE}) ===")

    exchange = ccxt.woo({"enableRateLimit": True})
    exchange.load_markets()

    ohlcv_15m = exchange.fetch_ohlcv(SYMBOL, timeframe="15m", limit=250)
    ohlcv_1h = exchange.fetch_ohlcv(SYMBOL, timeframe="1h", limit=250)
    ohlcv_4h = exchange.fetch_ohlcv(SYMBOL, timeframe="4h", limit=250)

    df15 = calc_indicators(ohlcv_15m)
    df1h = calc_indicators(ohlcv_1h)
    df4h = calc_indicators(ohlcv_4h)

    live_price = round(float(df15.iloc[-1]["close"]), 1)
    print(f"[시세 확인] 현재가: ${live_price:,.1f}")

    triggers = check_stage1_triggers(df15, df1h)
    print(f"[1단계 필터 결과] 감지 이벤트: {triggers}")

    if not triggers and not TEST_MODE:
        print("[종료] 유의미한 진입 이벤트 없음 → AI 호출 및 알림 생략")
        return

    derivatives = fetch_woox_derivatives(exchange)
    snapshot = {
        "exchange": "WOO X",
        "symbol": SYMBOL,
        "live_price": live_price,
        "stage1_triggers": triggers,
        "derivatives": derivatives,
        "tf_4h": summarize_tf(df4h, "4h"),
        "tf_1h": summarize_tf(df1h, "1h"),
        "tf_15m": summarize_tf(df15, "15m"),
    }

    print(f"[2단계 분석] Gemini ({GEMINI_MODEL}) 호출 중...")
    result = analyze_with_gemini(snapshot)
    print(f"[AI 결과] {json.dumps(result, ensure_ascii=False)}")

    signal = str(result.get("signal", "WAIT")).upper()
    confidence = int(result.get("confidence", 0) or 0)
    rr = float(result.get("risk_reward", 0) or 0)

    should_notify = TEST_MODE or (
        signal in ("LONG", "SHORT")
        and confidence >= MIN_CONFIDENCE
        and rr >= MIN_RR
    )

    if should_notify:
        sizing = calc_position_sizing(live_price, result)
        msg = format_telegram_message(snapshot, result, sizing, is_test=TEST_MODE)
        send_telegram(msg)
    else:
        print(
            f"[발송 생략] 컷라인 미달 (signal={signal}, conf={confidence}, R:R={rr})"
        )


if __name__ == "__main__":
    main()
