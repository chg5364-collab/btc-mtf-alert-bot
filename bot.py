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
# 기본 설정값 (필요 시 숫자만 바꿔서 튜닝 가능)
# ==========================================
SYMBOL = "BTC/USDT:USDT"         # CCXT 기준 WOO X 비트코인 무기한 선물 심볼
RAW_WOO_SYMBOL = "PERP_BTC_USDT" # WOO X 원본 심볼 (파생 데이터 백업 조회용)
MIN_CONFIDENCE = 75              # 알림 발송 최소 AI 신뢰도 점수 (0~100)
MIN_RR = 1.8                     # 알림 발송 최소 손익비 (Risk:Reward)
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

    # 2. 모멘텀 지표: RSI (14) - Wilder 방식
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

    # 1차 시도: CCXT 통합 메서드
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

    # 2차 백업: WOO X 공식 공개 REST API 직접 호출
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
    c = df.iloc[-2]  # 방금 마감된 확정 캔들 (리페인팅 방지)
    p = df.iloc[-3]  # 2봉 전 캔들

    if c["close"] > c["ema20"] > c["ema50"]:
        trend = "강한 상승(정배열)"
    elif c["close"] < c["ema20"] < c["ema50"]:
        trend = "강한 하락(역배열)"
    elif c["close"] > c["ema50"]:
        trend = "완만한 상승/조정"
    else:
        trend = "완만한 하락/반등"

    # 최근 20봉 고점/저점 (주요 단기 매물대 참고)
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
    """1단계 로컬 고속 필터: AI 정밀 분석을 호출할 만한 유의미한 이벤트 검출"""
    c15, p15 = df15.iloc[-2], df15.iloc[-3]
    c1h = df1h.iloc[-2]
    triggers = []

    # 1시간봉 추세 방향 확인
    bull_1h = c1h["close"] > c1h["ema50"] and c1h["ema20"] > c1h["ema50"]
    bear_1h = c1h["close"] < c1h["ema50"] and c1h["ema20"] < c1h["ema50"]
    trending_1h = c1h["adx"] >= 18

    # 조건 1: 상위 추세 방향 + 15분봉 EMA20/VWAP 눌림목 타점
    dist_ema20 = abs(c15["close"] - c15["ema20"]) / c15["close"] * 100
    dist_vwap = abs(c15["close"] - c15["vwap"]) / c15["close"] * 100
    near_support_res = (dist_ema20 <= 0.35) or (dist_vwap <= 0.35)

    if trending_1h and bull_1h and near_support_res and (35 <= c15["rsi"] <= 55):
        if c15["macd_hist"] > p15["macd_hist"] or c15["close"] > c15["open"]:
            triggers.append("상승 추세 중 EMA20/VWAP 눌림목 반등 시도")

    if trending_1h and bear_1h and near_support_res and (45 <= c15["rsi"] <= 65):
        if c15["macd_hist"] < p15["macd_hist"] or c15["close"] < c15["open"]:
            triggers.append("하락 추세 중 EMA20/VWAP 되돌림 저항 확인")

    # 조건 2: 거래량 급증 + 변동성 돌파
    candle_body = abs(c15["close"] - c15["open"])
    if c15["vol_ratio"] >= 1.5 and (
        c15["close"] > c15["bb_upper"]
        or c15["close"] < c15["bb_lower"]
        or candle_body >= c15["atr"] * 1.1
    ):
        triggers.append(f"거래량 급증({c15['vol_ratio']:.2f}배) 동반 변동성 돌파")

    # 조건 3: RSI 과매수 / 과매도 극단 구간
    if c15["rsi"] <= 32:
        triggers.append(f"15분봉 RSI 과매도 구간 진입({c15['rsi']:.1f})")
    elif c15["rsi"] >= 68:
        triggers.append(f"15분봉 RSI 과매수 구간 진입({c15['rsi']:.1f})")

    # 조건 4: 15분봉 MACD 0선/시그널 반전 + 거래량 유입
    macd_bull_flip = p15["macd_hist"] < 0 and c15["macd_hist"] > 0
    macd_bear_flip = p15["macd_hist"] > 0 and c15["macd_hist"] < 0
    if (macd_bull_flip or macd_bear_flip) and c15["vol_ratio"] >= 1.2:
        direction = "상승" if macd_bull_flip else "하락"
        triggers.append(f"15분봉 MACD 히스토그램 {direction} 전환 + 거래량 유입")

    return triggers


def analyze_with_gemini(market_snapshot: dict) -> dict:
    """2단계 Gemini API 정밀 MTF 분석 (JSON 구조화 출력)"""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    prompt = f"""
당신은 비트코인 무기한 선물 전문 퀀트 트레이더입니다.
아래 제공된 WOO X 거래소의 멀티 타임프레임(4시간봉, 1시간봉, 15분봉) 확정 지표와 파생 데이터를 객관적으로 교차 검증하여 데이 트레이딩 타점을 판단하세요.

[분석 원칙]
1. 추세 순행 우선: 4시간봉과 1시간봉의 추세(EMA 배열, ADX)가 같은 방향일 때 높은 점수를 주고, 역추세 진입은 매우 보수적으로(신뢰도 65점 이하) 평가하세요.
2. 횡보장 주의: 1시간봉 ADX가 20 미만이면 휩쏘 위험이 크므로 보수적으로 WAIT를 권장하세요.
3. 손절(SL)과 익절(TP) 설계: 반드시 15분봉 ATR(14), 최근 20봉 고점/저점, EMA/VWAP를 기준으로 구체적인 가격을 제시하고, 손익비(risk_reward)가 1.8 이상 나오지 않는 애매한 자리는 WAIT로 판단하세요.
4. 펀딩비가 극단적으로 치우쳐 있으면 반대 스퀴즈 리스크를 언급하세요.

[실시간 시장 데이터]
{json.dumps(market_snapshot, ensure_ascii=False, indent=2)}

반드시 아래 JSON 형식으로만 응답하세요:
{{
  "signal": "LONG 또는 SHORT 또는 WAIT",
  "confidence": 0에서 100 사이의 정수,
  "market_regime": "현재 장세 한 줄 요약 (예: 1시간·4시간 상승 추세 속 15분 눌림목)",
  "entry_zone": "추천 진입 가격대 (예: 94,200 ~ 94,450)",
  "stop_loss": "손절가 숫자 및 근거 (예: 93,650 / 15m ATR 1.5배 하단)",
  "take_profit_1": "1차 익절가 (예: 95,400)",
  "take_profit_2": "2차 익절가 (예: 96,200)",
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


def format_telegram_message(snapshot: dict, result: dict, is_test: bool) -> str:
    """가독성 높은 텔레그램 리포트 생성"""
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

    return (
        f"{emoji} <b>{header_tag}WOO X BTC 선물 MTF 분석: {html.escape(signal)}</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"⏰ 시각: {now_kst}\n"
        f"💰 현재가: <b>${price:,.1f}</b>\n"
        f"🎯 AI 신뢰도: <b>{conf}점 / 100점</b> | 손익비: <b>1 : {rr}</b>\n"
        f"📊 장세: {html.escape(str(result.get('market_regime', '-')))}\n"
        f"⚡ 감지 이벤트: {html.escape(triggers_text)}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📌 <b>매매 시나리오</b>\n"
        f"• 진입 구간: <code>{html.escape(str(result.get('entry_zone', '-')))}</code>\n"
        f"• 손절가(SL): <code>{html.escape(str(result.get('stop_loss', '-')))}</code>\n"
        f"• 1차 익절(TP1): <code>{html.escape(str(result.get('take_profit_1', '-')))}</code>\n"
        f"• 2차 익절(TP2): <code>{html.escape(str(result.get('take_profit_2', '-')))}</code>\n\n"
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

    # 1. WOO X 공개 시세 수집 (API 키 불필요)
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

    # 2. 1단계 필터 검사
    triggers = check_stage1_triggers(df15, df1h)
    print(f"[1단계 필터 결과] 감지 이벤트: {triggers}")

    if not triggers and not TEST_MODE:
        print("[종료] 유의미한 진입 이벤트 없음 → AI 호출 및 알림 생략")
        return

    # 3. WOO X 파생 데이터(펀딩비, OI) 및 MTF 요약 구성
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

    # 4. 2단계 Gemini AI 정밀 분석
    print(f"[2단계 분석] Gemini ({GEMINI_MODEL}) 호출 중...")
    result = analyze_with_gemini(snapshot)
    print(f"[AI 결과] {json.dumps(result, ensure_ascii=False)}")

    signal = str(result.get("signal", "WAIT")).upper()
    confidence = int(result.get("confidence", 0))
    rr = float(result.get("risk_reward", 0) or 0)

    # 5. 최종 컷라인 통과 시(또는 테스트 모드 시) 텔레그램 발송
    should_notify = TEST_MODE or (
        signal in ("LONG", "SHORT")
        and confidence >= MIN_CONFIDENCE
        and rr >= MIN_RR
    )

    if should_notify:
        msg = format_telegram_message(snapshot, result, is_test=TEST_MODE)
        send_telegram(msg)
    else:
        print(
            f"[발송 생략] 컷라인 미달 (signal={signal}, conf={confidence}, R:R={rr})"
        )


if __name__ == "__main__":
    main()
