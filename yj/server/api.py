# server/api.py

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timezone
from typing import Optional
import json
from pathlib import Path
import asyncio
import numpy as np
import logging
import os

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ws")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

STATE = Path("./artifacts/ui_state.json")
STATE.parent.mkdir(parents=True, exist_ok=True)
if not STATE.exists():
    STATE.write_text(json.dumps({"thresholds": {}}))

# --- config ---
DATA_DIR = Path("/Users/yejinlee/Desktop/yj_anomaly_ui/backend/artifacts/eval").resolve()

log.info("DATA_DIR set to: %s", DATA_DIR) 
STREAM_DELAY_S = float(os.environ.get("STREAM_DELAY", "0.05"))  # 재생 속도
STREAM_FILES = {
    "train": "evaluation_stream_train.jsonl",
    "val":   "evaluation_stream_val.jsonl",
    "test":  "evaluation_stream_test.jsonl",
}

# 예시: 라벨 이벤트 로더(필요 없으면 그대로 두세요)
def load_events(split: str):
    return []

class ThreshIn(BaseModel):
    split: str
    threshold: float

@app.get("/api/events")
def events(split: str = Query("test")):
    return load_events(split)

@app.post("/api/threshold")
def set_threshold(inp: ThreshIn):
    state = json.loads(STATE.read_text())
    state["thresholds"][inp.split] = inp.threshold
    STATE.write_text(json.dumps(state, indent=2))
    return {"ok": True}

# --- JSONL 유틸 ---
def iter_jsonl(path: Path):
    """jsonl 레코드를 순회하는 제너레이터"""
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                log.warning("skip bad json at line %d: %s", ln, e)

async def send_config(ws: WebSocket, split: str, first_record: dict):
    """feature_names/threshold/events를 포함한 config 송신"""
    # 1) 파일에 feature_names가 있으면 사용
    feature_names = first_record.get("feature_names")

    # 2) n_channels 또는 mae_ch 길이로 유추
    if not feature_names:
        n = first_record.get("n_channels")
        if not n:
            mae = first_record.get("mae_ch") or first_record.get("mae") or first_record.get("scores") or []
            n = len(mae) if isinstance(mae, (list, tuple)) else 0
        # 3) 그래도 없으면 기본값(ESA Mission1은 76채널)
        if not n:
            n = 76  # Mission1 요약 통계 표에 채널 수 76으로 제시. :contentReference[oaicite:0]{index=0}
        feature_names = [f"channel_{i+1}" for i in range(n)]

    state = json.loads(STATE.read_text())
    payload = {
        "n_channels": len(feature_names),
        "feature_names": feature_names,
        "aggregate": "median",
        "ch_scale": "raw",
        "threshold": state["thresholds"].get(split, 1.0),
        "events": load_events(split),
    }
    await ws.send_json({"type": "config", "payload": payload})
    return feature_names, payload["threshold"]

def to_mae_array(rec: dict, n: int) -> np.ndarray:
    """레코드에서 mae 벡터를 추출(또는 폴백 생성)"""
    mae = rec.get("mae_ch") or rec.get("mae") or rec.get("scores") or []
    mae = np.asarray(mae, dtype=float).reshape(-1)
    if mae.size == 0:
        mae = np.zeros(n, dtype=float)
    elif mae.size < n:
        mae = np.pad(mae, (0, n - mae.size))
    elif mae.size > n:
        mae = mae[:n]
    return mae

def topk_from(mae: np.ndarray, k: int = 5):
    idx = np.argsort(mae)[-k:][::-1]
    return [[int(i), float(mae[i])] for i in idx]

# --- WebSocket ---
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket, split: str = "test", start_at: Optional[str] = None):
    await ws.accept()

    # 시작 커서 파싱(필요시 확장)
    _start_dt = None
    if start_at:
        try:
            _start_dt = datetime.fromisoformat(start_at.replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            _start_dt = None

    # 스트림 파일 결정
    stream_file = (DATA_DIR / STREAM_FILES.get(split, STREAM_FILES["test"])).resolve()
    log.info("Using stream file: %s", stream_file)
    if not stream_file.exists():
        await ws.send_json({"type": "error", "message": f"stream file not found: {stream_file}"})
        return

    rec_iter = iter_jsonl(stream_file)
    try:
        first = next(rec_iter)
    except StopIteration:
        await ws.send_json({"type": "error", "message": "empty jsonl stream"})
        return

    
    feature_names, threshold = await send_config(ws, split, first)
    n = len(feature_names)

    async def send_tick(rec: dict, t_idx: int):
        mae = to_mae_array(rec, n)
        agg = float(np.median(mae))
        topk = topk_from(mae, k=min(5, n))
        flag = bool(rec.get("anomaly", {}).get("flag", agg >= threshold))
        truth = int(rec.get("truth", 0))

        tick = {
            "type": "tick",
            "t_s": rec.get("t_s", t_idx),
            "mae_ch": mae.tolist(), 
            "agg": agg,             
            "topk": topk,           
            "anomaly": {"flag": flag},
            "truth": truth,
        }
        log.info("[TICK] t=%s agg=%.4f mae[:5]=%s topk=%s",
                 tick["t_s"], agg, tick["mae_ch"][:5], topk)
        await ws.send_json(tick)

    # 첫 레코드 + 나머지 스트리밍
    t = 0
    await send_tick(first, t)
    t += 1
    try:
        for rec in rec_iter:
            await send_tick(rec, t)
            t += 1
            await asyncio.sleep(STREAM_DELAY_S)
    except WebSocketDisconnect:
        return
