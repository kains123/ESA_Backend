# Recommended: use a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

```
pip install -r requirements.txt
pip install tensorflow-cpu==2.15.*

## Training (prints/returns the path of the history graph file)
python -m yj.train --data_root ./data_root --epochs 5


python -m yj.evaluate \
  --data_root ./data_root \
  --model_path ./artifacts/model.keras \
  --norm_stats ./artifacts/norm_stats.npz \
  --split test --eval_h 30 --aggregate median --ch_scale median --auto_threshold


python -m yj.evaluate \
  --data_root ./data_root \
  --model_path ./artifacts/model.keras \
  --norm_stats ./artifacts/norm_stats.npz \
  --split train --eval_h 30 --aggregate median --ch_scale median --auto_threshold


python -m yj.evaluate \
  --data_root ./data_root \
  --model_path ./artifacts/model.keras \
  --norm_stats ./artifacts/norm_stats.npz \
  --split val --eval_h 30 --aggregate median --ch_scale median --auto_threshold


python -m yj.server  # ws://localhost:8000/ws?split=test
```


### Real-time streaming server (WebSocket: ws://localhost:8000/ws)
python -m yj.server --data_root ./data_root --model_path ./artifacts/model.keras

```
Data Structure (Example)
data_root/
  channels/
    channel_1.zip
    channel_2.zip
    ...
  labels.csv
  anomaly_types.csv   # (Optional) for class/subclass mode
```

labels.csv: should include StartTime, EndTime, ID (and other necessary columns)

Each channel zip contains pandas objects saved as pickles, with at least the columns time and value (first value column).