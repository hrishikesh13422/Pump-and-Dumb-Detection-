# Crypto Pump Detection & Early Warning System v2

Trained on 1,160 real Telegram pump events | 95 channels | 221 currencies

## Quick Start

### Step 1: Run Python Backend
```
pip install -r requirements.txt
python main.py
```

### Step 2: Run React Dashboard
```
cd dashboard
npm install
npm run dev
```
Browser opens at http://localhost:3000

### Custom Dataset
```
python main.py --data path/to/your_file.csv
```
Your CSV must have columns: Date, Channel, Currency, Exchange, success, pump_date

## Results (Real Dataset)
- CV F1 (All Structural): **0.7639** (+33.08% vs baseline)
- 45 structural features from OHLCV only
- PDI range: [0.216, 0.930]
- Early warning: 20.21% detection rate, 18.65h lead time

## Authors
- Hrishikesh Manoj Nair (RA231003011462)
- Mukunthan Srinivasan (RA231003011465)
- Guide: Dr. P. Murali
