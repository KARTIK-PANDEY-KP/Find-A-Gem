# Solana Memecoin Prediction: Research Compendium

## Overview

This document synthesizes research papers, industry reports, and algorithmic approaches
relevant to building a **Solana-first memecoin prediction system**. The system aims to
identify high-potential token launches early while filtering out rugs, pump-and-dumps,
and spam.

---

## 1. Core Research Papers

### 1.1 MemeTrans — Georgia Institute of Technology (Feb 2026)

**"MemeTrans: A Dataset for Detecting High-Risk Memecoin Launches on Solana"**
- Authors: Sihao Hu, Selim Furkan Tekin, Yichang Xu, Ling Liu
- Paper: https://arxiv.org/abs/2602.13480
- Code: https://github.com/git-disl/MemeTrans

**Why this matters:** This is the single most relevant paper for our system. It is
Solana-native, covers the launchpad-to-DEX migration lifecycle, and provides 122
engineered features specifically designed for memecoin launch risk detection.

**Dataset:**
- 41,470 memecoins that migrated from Pump.fun to DEX (Dec 2024 – Mar 2025)
- 30M+ transactions during launchpad sale
- 180M+ transactions after DEX migration
- Bundle-level traces revealing multi-account coordination

**122 Features across 5 groups:**

| Group | Description | Key Features |
|-------|-------------|--------------|
| **Context** | Launch metadata & environment | Launch duration, bonding curve tier reached, migration timing |
| **Trading Activity** | Transaction patterns & volume | Buy/sell counts, unique buyers, avg transaction size, volume acceleration |
| **Holding Concentration** | Token distribution metrics | Top-K holder %, Gini coefficient, HHI (Herfindahl-Hirschman Index) |
| **Time-Series Dynamics** | Behavioral patterns over time | Price velocity/acceleration in 1m/3m/5m windows, volume momentum |
| **Bundle-Level** | Multi-account coordination | Bundled account count, bundled supply %, sniper participation rate |

**Key findings:**
- High-risk launches show shorter launchpad sale duration
- Fewer unique buyers but larger per-buyer token accumulation
- More skewed holding concentrations
- Higher bundle (sniper) participation
- ML models trained on these features reduce financial losses by **56.1%**
- MLP performed best among tabular classifiers

**Models benchmarked:**
- Tabular: Logistic Regression, Random Forest, XGBoost, LightGBM, **MLP** (best)
- Time-series: LSTM, GRU, Transformer
- Feature ablation confirmed all 5 groups contribute signal

---

### 1.2 "A Midsummer Meme's Dream" — Sapienza/DTU (Jul 2025)

**"Investigating Market Manipulations in the Meme Coin Ecosystem"**
- Authors: Alberto Maria Mongardini, Alessandro Mei
- Paper: https://arxiv.org/abs/2507.01963
- Dataset: https://doi.org/10.5281/zenodo.17830943 (34,988 meme coins, open)

**Why this matters:** Largest cross-chain meme coin manipulation study. Defines novel
manipulation types (LPI) and provides detection algorithms with open-source code.

**Key contributions:**
- **82.8% of high-return tokens (>100% gain)** show manipulation evidence
- Defines **Liquidity Pool-Based Price Inflation (LPI)**: exploiting AMM x*y=k
  formula in low-liquidity pools for massive price inflation with tiny capital
- 62.9% of tokens subjected to profit extraction previously had artificial growth
- $9.3M+ documented losses across 17,000+ victim addresses

**Manipulation detection algorithms:**

1. **Wash Trading Detection** (3 methods):
   - Zero-Risk Position: buy/sell within 2% difference same day by same maker
   - Circular Volume: 99%+ daily volume from addresses that both buy and sell
   - Coordinated Manipulator Networks: same makers across multiple wash days

2. **LPI Detection** (2-phase):
   - Phase 1: >100% price increase in 24h with ≤20% volume growth or <$1000 volume
   - Phase 2: Buy volume ≥90% of total + ≤10 unique trading entities

3. **Pump-and-Dump Detection**:
   - RSI > 80 (overbought condition)
   - Pump: >50% price increase, >500% volume surge, within 24h
   - Dump: >30% price decline after peak, post-dump volume <50% of pump volume

4. **Rug Pull Detection**:
   - Single-day price drop >99%
   - Trading volume drop >99% in following days

**Solana-specific stats:**
- 11,809 Solana meme coins analyzed (33.8% of dataset)
- Solana tokens targeted by wash trading earlier (median 61 days vs 101+ elsewhere)
- LPI manipulation effective on Solana: median 661% price increase
- 80 of 121 "clean" high-performing tokens were on Solana (best success rate)

---

### 1.3 SolRPDS — ACM CODASPY '25 (Jun 2025)

**"SolRPDS: A Dataset for Analyzing Rug Pulls in Solana Decentralized Finance"**
- Paper: https://arxiv.org/abs/2504.07132
- Code: https://github.com/DeFiLabX/SolRPDS

**Key data:**
- 3.69 billion Solana transactions (Feb 2021 – Nov 2024)
- 62,895 suspicious liquidity pools identified
- 22,195 tokens exhibiting rug pull patterns
- Features: inactivity states, liquidity additions/removals, withdrawal amounts

**DeFi Sentinel extension:**
- Enriched from 12 to 113 features using 6 APIs
- XGBoost model achieved AUC = 0.910 for live rug pull detection

---

### 1.4 CoinCLIP — ACM WWW '25

**"CoinCLIP: A Multimodal Framework for Assessing Viability in Web3 Memecoins"**
- Paper: https://arxiv.org/abs/2412.07591
- Dataset: https://github.com/hwlongCUHK/Coin-Meme

**Approach:** Uses CLIP (visual-language model) to classify memecoin viability from:
- Token logos (visual modality)
- Token descriptions (text modality)
- Community engagement data (comments, timestamps)
- Labels: "Viable" (listed on Raydium) vs "Non-Viable"

**Relevance:** Could serve as a lightweight pre-filter for meme quality assessment
before running heavier on-chain models.

---

### 1.5 RPHunter — Code + Transaction Fusion (2025)

**"RPHunter: Unveiling Rug Pull Schemes via Code-and-Transaction Fusion Analysis"**
- Paper: https://arxiv.org/abs/2506.18398

**Key innovation:** Combines static smart contract code analysis with dynamic
transaction pattern analysis using GNNs:
- 95.3% precision, 93.8% recall
- Catches complex rug pull schemes that pure transaction analysis misses

---

### 1.6 Perseus — GNN Pump-and-Dump Mastermind Detection (2025)

**"Perseus: Tracing the Masterminds Behind Cryptocurrency Pump-and-Dump Schemes"**
- Paper: https://arxiv.org/abs/2503.01686

**Approach:** Uses temporal attributed graphs from social media + market data
- Detected 438 P&D masterminds
- Higher F1/precision than existing fraud detection methods
- Operated from Feb–Oct 2024

---

### 1.7 Threshold-Based P&D Detection (Feb 2025)

**"Detecting Crypto Pump-and-Dump Schemes: A Thresholding-Based Approach"**
- Available at: https://paperswithcode.com/paper/detecting-crypto-pump-and-dump-schemes-a

**Unsupervised approach:**
- EWMA (Exponentially Weighted Moving Averages) + volatility measures
- Particularly effective for low-liquidity tokens (our exact target)
- Filters market noise without labeled data

---

## 2. Industry Reports & Tools

### 2.1 Solidus Labs: "The 2025 Rug Pull Report" (2025)

**Key statistics for Solana:**
- **98.6% of Pump.fun tokens** collapse into worthless pump-and-dump schemes
- **93% of Raydium V4 liquidity pools** show rug pull characteristics
- 7M+ tokens deployed with ≥5 trades; only 97k maintain >$1000 liquidity
- Largest detected rug pull: $1.9M; median: $2,832
- Scammers consistently drain ~90%+ of liquidity

**Methodology insights:**
- Track remaining SOL in bonding curve pool after each buy/sell
- Discount tokens that successfully migrated to Raydium
- 90% liquidity removal threshold = definitive rug pull signal

### 2.2 Pine Analytics: "Exit Liquidity Machines" (2025)

**Deployer-funded sniping analysis:**
- 15,000+ tokens sniped via deployer-linked tactics in one month
- 4,600+ sniper wallets coordinating with 10,400+ deployers
- 87% success rate for coordinated snipes
- 55% of snipers exit within 1 minute
- ~40% of Pump.fun launches show suspicious sniping patterns

### 2.3 Birdeye Security Check

**Token security criteria (directly usable as features):**

| Criterion | Severity | Feature Type |
|-----------|----------|-------------|
| Fake Token | Critical | Token Info |
| Ownership Not Renounced | Critical | Token Info |
| Honeypot | Critical | Token Info |
| Freezable (SPL V2) | Critical | Token Extension |
| Freeze Authority Active | Critical | Token Extension |
| Jupiter Strict List membership | High Risk | Community |
| Top 10 Holders % | High Risk | Community |
| Owner Token % | High Risk | Dev |
| Update Authority Token % | High Risk | Dev |
| Buy/Sell Tax | High Risk | Token Extension |
| Transfer Fees Active | High Risk | Token Extension |
| Mintable | High Risk | Token Info |
| Mutable Info | Medium Risk | Token Info |
| Liquidity Burned % | Neutral | Liquidity |
| Liquidity Locked % | Neutral | Liquidity |
| LP Holders Count | Neutral | Liquidity |

---

## 3. Recommended Algorithms & Model Architecture

### 3.1 Three-Model Architecture

Based on the research, the optimal architecture uses three specialized models:

#### Model A: Rug / Collapse Probability (Safety Filter)

**Goal:** P(token dies or rugs within 24h)

**Best algorithms:**
- **XGBoost** — AUC 0.910 on SolRPDS (proven on Solana rug pulls)
- **MLP** — Best performer on MemeTrans high-risk detection
- **LightGBM** — Fast inference, handles categorical features well

**Key features (from research):**
- Deployer wallet history (# prior tokens, death rate, time between launches)
- Mint authority status (active = critical risk)
- Freeze authority status
- Top 10 holder concentration
- Bundled/sniper participation rate
- Liquidity lock/burn status
- Bonding curve completion speed
- Early holder distribution (Gini, HHI)

#### Model B: Pump Probability (+20%/+35%/+50% in 60m)

**Goal:** P(token reaches target return within time window)

**Best algorithms:**
- **Gradient Boosting (XGBoost/LightGBM)** — ~0.98 R² on crypto price features
- **LSTM/GRU** — For time-series patterns in first-minutes data
- **Transformer** — For capturing longer-range dependencies
- **EWMA-based anomaly detection** — Unsupervised baseline for low-liquidity tokens

**Key features (from research):**
- Unique buyer growth rate (1m/3m/5m windows)
- Buy/sell volume imbalance ratio
- Transaction acceleration (derivative of tx count)
- Price velocity and acceleration
- Liquidity growth rate post-launch
- Volume momentum indicators
- RSI (Relative Strength Index)
- Wash trading indicators (to identify artificial pumps)

#### Model C: Execution Feasibility

**Goal:** Can we actually enter and exit this trade?

**Features:**
- Current liquidity depth (SOL in pool)
- Bid-ask spread equivalent (AMM slippage at target size)
- Recent transaction frequency (can we get fills?)
- Pool age and stability
- DEX venue (Raydium, Meteora, PumpSwap)

### 3.2 Scoring Formula

```
score = P(pump) × P(survive) × execution_quality × regime_multiplier
```

Where:
- `P(pump)` = Model B output (probability of reaching target return)
- `P(survive)` = 1 - Model A output (probability of NOT rugging)
- `execution_quality` = Model C output (0-1 scale of trade feasibility)
- `regime_multiplier` = market-wide momentum factor (bull/bear/crab adjustment)

---

## 4. Feature Engineering Masterlist

### 4.1 Context Features (Launch Metadata)

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 1 | Launch platform | On-chain | Pump.fun / PumpSwap / Raydium LaunchLab / Meteora DBC |
| 2 | Bonding curve tier reached | Pump.fun data | Higher tier = more demand |
| 3 | Launchpad sale duration | On-chain timestamps | Shorter = either very hot or manipulated |
| 4 | Time since creation | On-chain | Lifecycle phase |
| 5 | Migration status | DEX data | Still bonding / just migrated / post-migration |
| 6 | Token name meme keywords | Token metadata | TF-IDF match to known meme categories |
| 7 | Token has website/social | Metadata scrape | Basic legitimacy signal |

### 4.2 Deployer / Creator Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 8 | Deployer prior token count | On-chain history | Serial deployers = high risk |
| 9 | Deployer prior token death rate | On-chain history | >80% death = serial rugger |
| 10 | Deployer average token lifespan | On-chain history | Short avg = spam factory |
| 11 | Deployer SOL balance | RPC | Low balance = likely throwaway wallet |
| 12 | Deployer account age | On-chain | New account = suspicious |
| 13 | Deployer-sniper funding links | Transaction tracing | Direct funding chain = coordinated |
| 14 | Creator token holdings % | On-chain | High % = dump risk |

### 4.3 Security Features (Birdeye/RugCheck)

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 15 | Mint authority active | On-chain (SPL) | Can create infinite tokens |
| 16 | Freeze authority active | On-chain (SPL) | Can freeze transfers (honeypot) |
| 17 | Ownership renounced | On-chain | Critical safety check |
| 18 | Honeypot flag | RugCheck/GoPlus | Can't sell = total loss |
| 19 | Transfer fee enabled | SPL Token-2022 | Hidden tax on trades |
| 20 | Max transfer fee | SPL Token-2022 | Upper bound of fee extraction |
| 21 | Mutable metadata | On-chain | Can change name/logo/website |
| 22 | Jupiter Strict List | Jupiter API | Community-verified token |
| 23 | RugCheck risk score | RugCheck API | Composite risk metric |
| 24 | Birdeye security score | Birdeye API | Composite security metric |

### 4.4 Holding Distribution Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 25 | Top 1 holder % | On-chain | Single-point-of-failure risk |
| 26 | Top 5 holders % | On-chain | Concentration risk |
| 27 | Top 10 holders % | On-chain | Standard concentration metric |
| 28 | Top 20 holders % | On-chain | Broader distribution check |
| 29 | Gini coefficient of holdings | Computed | Inequality measure |
| 30 | HHI (Herfindahl-Hirschman) | Computed | Market concentration index |
| 31 | Total unique holders | On-chain | More holders = more distributed |
| 32 | Holder growth rate (1m/5m/15m) | On-chain time series | Organic growth signal |
| 33 | Fresh wallet holder % | On-chain | New wallets = potential sock puppets |
| 34 | Airdrop recipient % | On-chain | Fake distribution tactic |

### 4.5 Bundle / Sniper Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 35 | Bundle transaction count | Jito bundle data | Coordinated execution |
| 36 | Bundled supply % | Bundle traces | Multi-account concealment |
| 37 | Same-block sniper count | On-chain | Frontrunning bot presence |
| 38 | Sniper-deployer funding link | Transaction graph | Insider collusion indicator |
| 39 | Sniper exit time (median) | On-chain | Fast exit = dump intent |
| 40 | Bundled account count | Bundle traces | Scale of coordination |

### 4.6 Trading Activity Features (First Minutes)

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 41 | Total transactions (1m/3m/5m) | On-chain | Activity level |
| 42 | Unique buyers (1m/3m/5m) | On-chain | Organic interest signal |
| 43 | Buy count / Sell count ratio | On-chain | Demand imbalance |
| 44 | Buy volume / Sell volume ratio | On-chain | Capital flow direction |
| 45 | Average buy size (SOL) | On-chain | Retail vs whale |
| 46 | Max single buy size | On-chain | Whale presence |
| 47 | Transaction count acceleration | Computed | 2nd derivative of activity |
| 48 | New unique buyer rate | Computed | Fresh interest momentum |
| 49 | Repeat buyer ratio | On-chain | Wash trading signal if high |
| 50 | Median time between trades | On-chain | Trading frequency |

### 4.7 Price / Volume Time-Series Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 51 | Price change (1m/3m/5m/15m/1h) | DEX data | Multi-timeframe momentum |
| 52 | Price velocity | Computed | 1st derivative of price |
| 53 | Price acceleration | Computed | 2nd derivative of price |
| 54 | Volume (1m/3m/5m/15m/1h) | DEX data | Activity magnitude |
| 55 | Volume change rate | Computed | Volume momentum |
| 56 | VWAP deviation | Computed | Price-volume divergence |
| 57 | RSI (relative strength index) | Computed | Overbought/oversold signal |
| 58 | Price-volume correlation | Computed | Healthy if positive |
| 59 | Volatility (std of returns) | Computed | Risk measure |
| 60 | Max drawdown from ATH | Computed | Recovery potential |

### 4.8 Liquidity Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 61 | Total liquidity (SOL in pool) | DEX data | Trading depth |
| 62 | Liquidity growth rate | DEX time series | Pool health |
| 63 | Liquidity burned % | On-chain | Permanent lock signal |
| 64 | Liquidity locked % | On-chain | Temporary lock |
| 65 | LP holder count | On-chain | Liquidity decentralization |
| 66 | Slippage at $100/$500/$1000 | AMM math | Execution feasibility |
| 67 | Market cap / Liquidity ratio | Computed | Overvaluation signal if high |
| 68 | Fully diluted valuation | Computed | Total potential supply value |

### 4.9 Manipulation Detection Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 69 | Wash trading score | Computed | Zero-risk position detection |
| 70 | Circular volume % | Computed | Same-address buy-sell loops |
| 71 | LPI indicator | Computed | Low-volume extreme price pump |
| 72 | Coordinated network score | Graph analysis | Linked manipulator wallets |
| 73 | Volume spike without price move | OHLCV | Classic wash trading signal |
| 74 | Price spike without volume | OHLCV | LPI manipulation signal |

### 4.10 Market Regime Features

| # | Feature | Source | Notes |
|---|---------|--------|-------|
| 75 | SOL price (current) | Oracle/DEX | Base asset health |
| 76 | SOL price change (1h/4h/24h) | Oracle/DEX | Market sentiment |
| 77 | Solana memecoin index | Aggregated | Sector momentum |
| 78 | New token launch rate (1h) | On-chain | Market saturation |
| 79 | Average memecoin lifespan (24h) | On-chain | Market quality |
| 80 | Gas/priority fee level | RPC | Network congestion |

---

## 5. Data Stack & APIs

### 5.1 Discovery Layer
| Source | Purpose | API |
|--------|---------|-----|
| DEX Screener | New token discovery, OHLCV | https://docs.dexscreener.com |
| GeckoTerminal | Pool/pair discovery, OHLCV | https://www.geckoterminal.com/dex-api |
| Birdeye | Token discovery + security + pricing | https://docs.birdeye.so |

### 5.2 Security / Risk Layer
| Source | Purpose | API |
|--------|---------|-----|
| RugCheck | Solana token risk scanning | https://api.rugcheck.xyz |
| Birdeye Security | Token security criteria | https://docs.birdeye.so/docs/security |
| GoPlus | Multi-chain token security | https://docs.gopluslabs.io |
| Token Sniffer | Rug pull detection scores | https://tokensniffer.com/api |

### 5.3 On-Chain Data Layer
| Source | Purpose | Notes |
|--------|---------|-------|
| Solana RPC | Raw transactions, account data | Helius/Quicknode/Alchemy |
| Helius DAS | Parsed transaction data, webhooks | https://docs.helius.dev |
| Jito Bundle API | Bundle trace data | Sniper/MEV detection |
| Jupiter API | Token list, pricing, routing | https://station.jup.ag |

### 5.4 Analytics Layer
| Source | Purpose | Notes |
|--------|---------|-------|
| Dune Analytics | Historical SQL queries | https://dune.com |
| Flipside | Solana analytical data | https://flipsidecrypto.xyz |
| Arkham Intelligence | Wallet clustering/labeling | Entity identification |

---

## 6. Implementation Roadmap

### Phase 1: Data Pipeline (Week 1-2)
- [ ] Set up Solana RPC connection (Helius recommended)
- [ ] Build token discovery pipeline (DEX Screener + Birdeye)
- [ ] Implement security check pipeline (RugCheck + Birdeye Security)
- [ ] Create deployer history tracker
- [ ] Build transaction parser for Pump.fun / Raydium / Meteora events

### Phase 2: Feature Engineering (Week 2-3)
- [ ] Implement context features (launch metadata)
- [ ] Build holding distribution calculator
- [ ] Create bundle/sniper detector
- [ ] Implement first-minutes trading features
- [ ] Build manipulation detection features (wash trading, LPI)
- [ ] Create market regime features

### Phase 3: Model Training (Week 3-4)
- [ ] Download and study MemeTrans dataset as training foundation
- [ ] Download and study SolRPDS dataset for rug pull labels
- [ ] Train Model A (rug/collapse probability) — XGBoost baseline
- [ ] Train Model B (pump probability) — LightGBM + LSTM ensemble
- [ ] Build Model C (execution feasibility) — rule-based + light ML
- [ ] Implement scoring formula

### Phase 4: Live System (Week 4-6)
- [ ] Build real-time token monitor (websocket/polling)
- [ ] Implement scoring pipeline
- [ ] Build alerting system
- [ ] Backtesting framework
- [ ] Performance monitoring

---

## 7. Key Datasets to Download

| Dataset | Size | Source | Use |
|---------|------|--------|-----|
| MemeTrans | 41k tokens, 200M+ txns | https://github.com/git-disl/MemeTrans | Primary training data |
| Meme Coin Manipulation | 34,988 tokens | https://doi.org/10.5281/zenodo.17830943 | Cross-chain manipulation labels |
| SolRPDS | 62,895 pools | https://github.com/DeFiLabX/SolRPDS | Rug pull training data |
| Coin-Meme | Multimodal | https://github.com/hwlongCUHK/Coin-Meme | Visual/text features |

---

## 8. References

1. Hu, S. et al. "MemeTrans: A Dataset for Detecting High-Risk Memecoin Launches on Solana." arXiv:2602.13480, 2026.
2. Mongardini, A.M. & Mei, A. "A Midsummer Meme's Dream: Investigating Market Manipulations in the Meme Coin Ecosystem." arXiv:2507.01963, 2025.
3. Alhaidari et al. "SolRPDS: A Dataset for Analyzing Rug Pulls in Solana Decentralized Finance." ACM CODASPY '25, 2025.
4. Long et al. "CoinCLIP: A Multimodal Framework for Assessing Viability in Web3 Memecoins." ACM WWW '25, 2025.
5. Solidus Labs. "The 2025 Rug Pull Report: Rug Pulls and Pump-and-Dumps on Solana." 2025.
6. Pine Analytics. "Exit Liquidity Machines." 2025.
7. RPHunter. "Unveiling Rug Pull Schemes via Code-and-Transaction Fusion Analysis." arXiv:2506.18398, 2025.
8. Perseus. "Tracing the Masterminds Behind Cryptocurrency Pump-and-Dump Schemes." arXiv:2503.01686, 2025.
9. HyPV-LEAD. "Proactive Early-Warning of Cryptocurrency Anomalies." arXiv:2509.03260, 2025.
10. Birdeye Documentation. "Security Check." https://docs.birdeye.so/docs/security
