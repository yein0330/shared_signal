# Shared Prefill 기반 비용-효율적 Edge-Cloud 라우팅 및 헤드 선별 문맥 압축 — 통합 실험 보고서

> **작성일:** 2026-11-30  
> **워크스페이스:** `rtx4090_shared_prefill_v2`  
> **핵심 결론:** 1회 Shared Prefill에서 얻은 **중후반 레이어 Capability Probe + Early-Exit 출력 신호(`m=8~16`)**로 오답을 선별하고, **중후반 레이어 토큰별 Top-4 헤드 어텐션(`midlate:c_topk4`, `keep=30%`)**으로 문맥을 압축해 서버로 전송하면, **서버 전송 토큰을 전체의 10.4%(약 90% 절감)로 줄이고도 동일 정확도의 무압축 오프로딩 대비 2.00× 서버 토큰을 절감(`+1.58%p` Iso-Token 우위)**하며, 동시에 **오프로딩 구간 로컬 낭비 디코딩의 52~74%를 제거**합니다.

---

## 1. 연구 진화 및 핵심 발견 요약

초기 가설(충돌 기반 라우팅 `R1`, 충돌 가중 압축 `C2`, 동적 $\alpha$ `C3`, 동적 예산 배분 축 A)을 엄격한 통제 실험(`Ctrl-A/B/C`, `Iso-Token`)으로 검증해 **가짜/교란 효과를 전부 걸러내고 진짜 유효 메커니즘만 남긴 결과**입니다.

| 구성 요소 | 초기/후보 가설 | 통제·Ablation 판정 | 확정 메커니즘 및 근거 |
|---|---|---|---|
| **내부 표현 라우팅 (`capF`)** | 중후반 hidden state 선형 프로브 | **GO (핵심)** | 4개 SLM 전부 1위(AUROC `0.75~0.79`), 3-Judge 검증 통과, 과제당 라벨 `k=20` LOTO로 일반화 |
| **충돌 신호 (`R1`)** | 후반 층 잔차 코사인 거리 | **NO-GO (폐기)** | `Ctrl-A`: `k=20`에서 `R1` 제거 시 오히려 AUROC `+0.6~1.6%p` 상승 (두 Judge 공통) |
| **충돌 가중 `C2` / 동적 $\alpha$ `C3`** | 충돌 가중 어텐션 + 적응형 $\alpha_{\text{dyn}}$ | **NO-GO (폐기)** | `Ctrl-B/C`: `C3_shuffled`와 완전 동률(`Δ=0.00%p`), 단순 후반 균등 평균(`c_uniform`, $\alpha=1$)이 `C3`를 이김 |
| **축 A: Iso-Token 동적 예산** | 분산도/실패확률 기반 `keep` 가변 할당 | **NO-GO (폐기)** | 동일 토큰(`±0.004%`) 기준 노이즈 수준(`+0.65%p`), `midlate:c_topk4`와 결합 시 오히려 `-1.94~-3.23%p` 하락 |
| **축 B: 헤드 선별 압축 (`midlate:c_topk4`)** | 마지막 층 제외 중후반 17층 + 토큰별 상위 4헤드 평균 | **GO (핵심)** | `late5:c_uniform` 대비 오프로딩 Acc `+2.26~2.91%p` 일관 상승, **무압축 Pareto 곡선 돌파 (`+1.58%p`, 2.00× 토큰 절감)** |
| **Early-Exit 라우팅 (`m=8~16`)** | Zero-Decode(`m=0`) ↔ Full Cascade(`m=64`) 중간점 | **GO (핵심)** | `m=8`: 낭비 로컬 디코딩 **-74.1%** 절감하면서 Full Cascade 정확도 이득의 **94.4%** 회수; `m=16`: **-52.1%** 절감·사실상 무손실 |

---

## 2. 벤치마크 및 평가 프로토콜

- **다양 과제 벤치마크 (13개 과제, 총 1,030건 / `evidence_lost` 제외 유효 974건):**
  - `dialog` (CoQA multi-turn, 200건)
  - `longmem` (LongMemEval oracle 6개 subtype 층화 추출: `single-session-user`, `single-session-assistant`, `single-session-preference`, `multi-session`, `knowledge-update`, `temporal-reasoning`, 230건 / 유효 228건)
  - `multihop` (LongBench `hotpotqa`, `2wikimqa`, `musique`, 300건 / 유효 254건)
  - `singledoc` (LongBench `qasper`, `multifieldqa_en`, `narrativeqa`, 300건 / 유효 292건)
- **Zero-Leakage 평가:** 모든 라우터는 **Leave-One-Task-Out (LOTO)**로 평가(held-out 과제 1개는 프로브·스케일러·조합기 학습에서 완전 배제, 나머지 12개 과제에서 **과제당 20개 라벨 = 총 240건**만 사용).
- **독립 교차 계열 LLM-Judge:** 종단간(E2E) 실험에서 Local SLM(`Qwen2.5-3B-Instruct`)과 Server LLM(`Qwen2.5-7B-Instruct`)이 동일 Qwen 계열이므로, 자기 채점 편향을 차단하기 위해 제3 계열 **`meta-llama/Llama-3.1-8B-Instruct`**를 단일 공식 채점기로 사용(LongMemEval 공식 프롬프트, 첫 토큰 `P(Yes) > P(No)`).

---

## 3. Phase 1: 4개 모델 일반화 및 3-Judge 자기 채점 편향 검증

### 3.1 4개 SLM 교차 일반화 (`results/reverse_analysis/cross_model_summary.csv`, 전 라벨 LOTO)

| 지표 | Qwen2.5-3B | Qwen2.5-7B | Llama-3.1-8B | Phi-3.5-mini |
|---|---:|---:|---:|---:|
| judge 오답률 (Qwen-7B judge) | 0.468 | 0.408 | 0.429 | 0.469 |
| **조합 신호 AUROC (`C_capF+output+R1`)** | **0.786** | **0.792** | **0.791** | **0.752** |
| L 레이어 probe 단독 (`probe_full`) | 0.765 | 0.757 | 0.788 | 0.718 |
| 출력 엔트로피 단독 (`out_mean_ent`) | 0.716 | 0.745 | 0.759 | 0.733 |
| 생성 전 조합 (`prefill_only`) | 0.745 | 0.734 | 0.781 | 0.728 |
| 기존 `R0_final_entropy` | 0.609 | 0.553 | 0.748 | 0.716 |
| `ErrCap@30%` (조합 / R0) | 50% / 36% | 54% / 30% | 52% / 49% | 50% / 45% |
| 처음 보는 과제 난이도 순위 (Spearman) | 0.90 | 0.30* | 0.80 | 0.74 |
| 내부 CV 선택 레이어 (전체 깊이 대비) | L28/36 (78%) | L19/28 (68%) | L18/32 (56%) | L21–25/32 (66–78%) |

### 3.2 `Qwen2.5-7B` 3-Judge 삼각검증 (자기 채점 편향 확인)

| 지표 (`N=974`) | Qwen-7B (자기 채점) | Llama-3.1-8B Judge | Gemma-2-9B Judge |
|---|---:|---:|---:|
| judge 오답률 | 0.408 | 0.344 | 0.333 |
| E2 처음 보는 과제 Spearman (`probe_full`, CV) | 0.303 | **0.525** | **0.465** |
| E2 Spearman (`L22` 고정, E4a `all`) | 0.498 | **0.608** | **0.613** |
| **E3 조합 신호 AUROC** | **0.792** | **0.736** | **0.761** |
| E3 `R0_final_entropy` AUROC | 0.553 | 0.569 | 0.538 |
| E3b `ErrCap@30%` (조합 / R0) | 54.4% / 30.2% | **51.9%** / 31.6% | **56.2%** / 28.7% |

- **결론:** 자기 채점 편향이 부분적으로 작용해 교차 계열 judge에서 `qasper` 오답률이 정상화되며 E2 Spearman이 `0.303 → 0.465~0.525` (`L22` 기준 `0.61`)로 회복됨. 조합 신호 1위와 `R0` 대비 `ErrCap@30%` +20%p 이상 우위는 3개 judge 모두에서 견고하게 유지됨.

---

## 4. Phase 2: 통제 실험 (`Ctrl-A/B/C`) 및 압축·예산 Ablation

![Controls and Ablation](figures/fig3_controls_and_ablation.png)

### 4.1 `Ctrl-A`: 라우팅에서 `R1` 순수 기여도 (Qwen2.5-3B L28 LOTO, 5-seed paired Δ)

| Judge | 라벨 수 | 비교 (`with R1 - without R1`) | ΔAUROC (valid) | ΔErrCap@30% (valid) | 판정 |
|---|---|---|---:|---:|---|
| Llama-8B | `k=20` | `C_capF+output+R1` vs `C_capF+output` | **-0.0073** | **-0.0090** | `R1` 제거 우세 |
| Llama-8B | `k=20` | `C_capF+R0+R1` vs `C_capF+R0` | **-0.0157** | **-0.0105** | `R1` 제거 우세 |
| Qwen-7B | `k=20` | `C_capF+output+R1` vs `C_capF+output` | **-0.0061** | **-0.0066** | `R1` 제거 우세 |
| Llama-8B | `all` | `C_capF+output+R1` vs `C_capF+output` | +0.0024 | -0.0071 | 기여 0 (`<0.005`) |

### 4.2 `Ctrl-B/C`: 충돌 가중(`C2`) 및 동적 $\alpha$ (`C3`) 교란 검증 (`N_routed=309`, $\overline{\alpha_{\text{dyn}}}=0.6647$)

| 구분 | 압축 방식 | 유효 Acc (`N=974`) | 오프로딩 Acc (`N=309`) | 맞힌 건수 (`/309`) | 핵심 해석 |
|---|---|---:|---:|---:|---|
| Ref | `C0_base` (마지막 단일 층) | 0.5729 | 0.3042 | 94 | 마지막 출력 층 노이즈 심각 |
| Ref | `C2_topdown` (충돌 $\alpha=0.3$) | 0.5862 | 0.3463 | 107 | — |
| Ref | `C3_adaptive` (동적 $\alpha_{\text{dyn}}$) | 0.5965 | 0.3786 | 117 | — |
| **Ctrl-B** | `C3_shuffled` ($\alpha_{\text{dyn}}$ 셔플) | 0.5945 | **0.3786** | **117** | 적응성 0 (`Δ=0.00%p`, 6승 6패) |
| **Ctrl-B** | `C2_pure_topdown` ($\alpha=1.0$) | 0.5996 | 0.3981 | 123 | `w_base`를 아예 버릴수록 상승 |
| **Ctrl-C** | `C2_uniform_0.3` (균등 $\alpha=0.3$) | 0.5924 | 0.3657 | 113 | 동일 $\alpha$에서 충돌가중보다 `+1.94%p` 승 |
| **Ctrl-C** | `C2_uniform_mean` (균등 $\alpha=0.665$) | 0.5965 | 0.3819 | 118 | 동일 $\alpha$에서 충돌가중보다 `+1.62%p` 승 |
| **Ctrl-C** | **`C2_pure_uniform` (단순 후반 5층 평균)** | **0.5975** | **0.3851** | **119** | **충돌/동적 $\alpha$ 없이 `C3_adaptive`를 이김** |

### 4.3 축 B (헤드 선별 압축) vs. 축 A (엄격한 Iso-Token 동적 예산)

- **축 B (GO):** 마지막 출력 층(`L35`)을 제외한 **중후반 17층(`L18..L34`)에서 토큰별 상위 4헤드 평균(`midlate:c_topk4`)**을 취하면 두 라우터 모두에서 `late5:c_uniform`을 일관되게 상회합니다.
  - Zero-Decode (`probe_full_k20`, `keep=30%`): `0.5770 → 0.5852` (오프로딩 **`+2.91%p`**, 32승 23패)
  - Cascade (`C_capF+output_k20`, `keep=30%`): `0.5986 → 0.6057` (오프로딩 **`+2.26%p`**, `longmem +1.32%p`)
- **축 A (NO-GO):** 실제 전송 토큰 총합(`635,065`)을 ±0.004% 내로 일치시킨 Iso-Token 비교에서 `A1_Dispersion`/`A3_Combined`는 `+0.65%p` (28승 26패) 노이즈 수준에 그쳤고, `midlate:c_topk4`와 결합하자 **Zero-Decode `-1.94%p`, Cascade `-3.23%p` 하락**해 폐기 확정.

---

## 5. Phase 3: 2축 비용-효율 Pareto Frontier (최종 메인 결과)

### 5.1 서버 토큰 비용 2D Pareto (`C_capF+output_k20` + `midlate:c_topk4` vs. 무압축 `Full_Context`)

![Server Token Pareto Frontier](figures/fig1_server_token_pareto.png)

| 방식 (`C_capF+output_k20` 기준) | Offload | Keep | 실제 서버 토큰(%) | 전체 Acc (`N=1030`) | 유효 Acc (`N=974`) | 동일 토큰 무압축 `Full` | **Iso-Token 우위** | 동일 Acc용 `Full` 토큰 | **토큰 절감 배수** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Local_SLM_Only` | 0% | — | 0.00% | 0.5427 | 0.5688 | — | — | — | — |
| `C0_base` (참고: 마지막 층) | 30% | 30% | 10.43% | 0.5437 | 0.5729 | 0.5899 | **-1.70%p (패배)** | 3.7% | 0.35× |
| `Cas_off15_k30` (`midlate:c_topk4`) | 15% | 30% | 5.65% | 0.5650 | 0.5945 | 0.5801 | **+1.44%p** | 11.66% | **2.06×** |
| `Cas_off20_k30` (`midlate:c_topk4`) | 20% | 30% | 7.42% | 0.5689 | 0.5986 | 0.5832 | **+1.54%p** | 14.46% | **1.95×** |
| **`Cas_off30_k30` (최적점 ★)** | **30%** | **30%** | **10.43%** | **0.5757** | **0.6057** | **0.5899** | **+1.58%p (최대)** | **20.84%** | **2.00×** |
| `Cas_off30_k40` (`midlate:c_topk4`) | 30% | 40% | 13.92% | 0.5806 | 0.6078 | 0.5982 | +0.96%p | 21.96% | 1.58× |
| `Cas_off30_k50` (`midlate:c_topk4`) | 30% | 50% | 17.40% | 0.5728 | 0.6016 | 0.6027 | -0.11%p | 16.87% | 0.97× |
| `Cas_off40_k40` (`midlate:c_topk4`) | 40% | 40% | 17.83% | 0.5845 | 0.6109 | 0.6036 | +0.73%p | 24.13% | 1.35× |
| `Cas_off30_Full` (무압축 상한) | 30% | 100% | 34.93% | 0.5942 | 0.6242 | 0.6242 | 0.00%p | 34.93% | 1.00× |
| `Server_Only_100%` | 100% | 100% | 100.00% | 0.6252 | 0.6561 | 0.6561 | — | 100.00% | — |

- **핵심 해석:**
  1. **단순 압축(`C0_base`)은 무압축 라우팅에 완패**(`57.29% < 58.99%`)하지만, **`midlate:c_topk4`는 `keep=20~40%` 전 구간에서 무압축 Pareto 곡선을 명확히 돌파**합니다.
  2. **`keep=30%`가 전역 최적점**이며, `keep=50%`는 모든 오프로딩 비율(15/20/30/40%)에서 `keep=30~40%`보다 떨어집니다(불필요한 방해 문맥 재유입; 실제로 `multihop`은 `keep=40%` `0.4764`가 무압축 `0.4528`을 `+2.36%p` 상회).

### 5.2 로컬 디코딩 지연 Pareto — Early-Exit (`m ∈ {0, 1, 2, 4, 8, 16, 64}`, 30% 오프로딩)

![Edge Early-Exit Pareto](figures/fig2_early_exit_pareto.png)

| 모드 | 오프로딩 시 로컬 디코딩 | **낭비 디코딩 절감** | 전체 로컬 디코딩 | `Full_Context` 유효 Acc | **`midlate:c_topk4 (k=30%)` 유효 Acc** | `longmem` (`Full` / `k30`) |
|---|---:|---:|---:|---:|---:|---:|
| `m=0` (Zero-Decode) | 0.00 tok | **100.0%** | 65.8% | 0.5945 | 0.5852 | 0.557 / 0.509 |
| `m=1` (Prefill 1tok) | 1.00 tok | **95.9%** | 70.9% | 0.6037 | 0.5914 | 0.588 / 0.540 |
| `m=2` (Early-Exit 2tok) | 1.98 tok | **92.6%** | 69.3% | 0.6078 | **0.5975** | 0.601 / 0.544 |
| `m=4` (Early-Exit 4tok) | 3.95 tok | **86.3%** | 69.2% | 0.6129 | 0.5965 | 0.610 / 0.548 |
| **`m=8` (2축 균형점 ★)** | **7.65 tok** | **74.1%** | **73.0%** | **0.6211** | **0.6006** | **0.618 / 0.557** |
| **`m=16` (무손실 절감점 ★)** | **14.19 tok** | **52.1%** | **81.0%** | **0.6211** | **0.6037** | **0.597 / 0.548** |
| `m=64` (Full Cascade) | 30.53 tok | 0.0% | 100.0% | 0.6242 | 0.6057 | 0.614 / 0.561 |

### 5.3 최종 권장 3단계 비용-효율 동작점

| 운용 프로파일 | 설정 | 서버 토큰 절감 | 낭비 로컬 디코딩 절감 | 유효 Acc (`N=974`) |
|---|---|---:|---:|---:|
| **극한 저지연 (Edge-First)** | `m=2` Early-Exit + `off=30%, keep=30%` (`midlate:c_topk4`) | **-89.9%** (`10.1%` 전송) | **-92.6%** (`1.98` tok) | **0.5975** |
| **2축 최적 균형점 ★** | **`m=8` Early-Exit + `off=30%, keep=30%` (`midlate:c_topk4`)** | **-89.6%** (`10.4%` 전송) | **-74.1%** (`7.65` tok) | **0.6006** |
| **최대 정확도/클라우드 효율 ★** | **`m=16/64` + `off=30%, keep=30%` (`midlate:c_topk4`)** | **-89.6%** (`10.4%` 전송) | **-52.1% / 0%** | **0.6037 / 0.6057** (**2.00×** vs Full) |

---

## 6. Phase 4: 논문 보강 4대 검증 (`Exp 16`~`Exp 19`)

### 6.1 Exp 16 — k-shot 라벨 효율성 스윕 (`N=974` valid, 5-seed LOTO, Llama-8B Judge)
- **0-shot 기준선 (`R0_final_entropy`):** `AUROC = 0.6183`, `AUPRC = 0.5454`, `ErrCap@30% = 0.3881`

| Router (`R1` 제외) | 지표 | `k=5` (60건) | `k=10` (120건) | `k=20` (240건) | `k=50` (600건) | `all` |
|---|---|---:|---:|---:|---:|---:|
| `probe_full (m=0)` | AUROC | `0.6413±0.0121` | `0.6740±0.0313` | `0.7022±0.0257` | `0.6965±0.0140` | `0.7115` |
| `C_capF+output (m=8)` | AUROC | `0.5882±0.0230` | `0.6497±0.0376` | `0.6756±0.0253` | `0.6961±0.0102` | `0.7215` |
| `C_capF+output (m=16)` | AUROC | `0.6419±0.0080` | `0.6951±0.0087` | `0.7085±0.0182` | `0.7239±0.0107` | `0.7370` |
| **`C_capF+output (m=64)`** | **AUROC** | **`0.6536±0.0178`** | **`0.7154±0.0130`** | **`0.7193±0.0116`** | **`0.7393±0.0093`** | **`0.7561`** |
| `C_capF+output (m=16)` | ErrCap@30% | `0.4033±0.0102` | `0.4333±0.0147` | `0.4533±0.0138` | `0.4562±0.0117` | `0.4524` |
| **`C_capF+output (m=64)`** | **ErrCap@30%** | **`0.4271±0.0171`** | **`0.4543±0.0072`** | **`0.4681±0.0151`** | **`0.4690±0.0089`** | **`0.4643`** |

- **결론:** `k=10`건/과제(총 120건)만으로 `R0`를 `+7.7~9.7%p` 상회하며, `k=20`에서 이미 `all`-라벨 `ErrCap@30%`와 **100% 포화**됩니다.

### 6.2 Exp 16 — Evidence Recall & Noise Ratio 정량화 (`C_capF+output_m64`, 유효 오프로딩 구간)

| Condition | Avg Kept Tok | `ALL` Non-triv Ans Recall | `dialog` Ans Recall | `multihop` Ans Recall / Srv Acc | `longmem` `has_answer` Turn Recall / Turn Noise / Srv Acc | `ALL` Noise Tok | `ALL` Routed Srv Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0_base (k=30%)` | 1,780 | 0.2137 | 0.1786 | 0.4783 / — | **0.1753** / 0.9845 / 0.3333 | 1,784 | — |
| `late5:c_uniform (k=30%)` | 1,781 | 0.2949 | 0.5714 | 0.5870 / 0.2885 | **0.3394** / 0.9685 / 0.3646 | 1,775 | 0.3944 |
| `midlate:c_topk4 (k=20%)` | 1,185 | 0.3205 | 0.6071 | 0.6739 / 0.3654 | **0.4497** / 0.9199 / 0.3750 | 1,179 | 0.3873 |
| **`midlate:c_topk4 (k=30%)`** | **1,780** | **0.3462** | **0.6429** | **0.7391** / 0.3269 | **0.4635** / 0.9431 / **0.3958** | **1,778** | **0.4190** |
| **`midlate:c_topk4 (k=40%)`** | **2,375** | **0.3718** | **0.6429** | **0.7609** / **0.4231** | **0.5738** / 0.9504 / 0.3750 | **2,373** | **0.4261** |
| `midlate:c_topk4 (k=50%)` | 2,969 | 0.3761 | 0.6429 | 0.7609 / **0.3077** | 0.6623 / 0.9558 / 0.3958 | **2,967** | **0.4049** |
| `Full_Context (100%)` | 5,964 | 0.4188 | 0.6786 | 0.8913 / 0.3077 | 1.0000 / 0.9677 / 0.5208 | 5,884 | 0.4824 |

- **메커니즘 증명:** ① `keep=30%`에서 `midlate:c_topk4`는 `LongMemEval` 실제 `has_answer` 근거 턴 보존율을 `C0_base(17.5%) → 46.4%`로 **2.64배** 끌어올림. ② `keep=40% → 50%` 확대 시 `dialog`/`multihop` 정답 보존율은 `+0.0%p` 포화되는 반면 방해 문맥 토큰이 `+594토큰(+25%)` 급증(`multihop` `+786토큰`)하며 `multihop` 서버 정확도가 `42.3% → 30.8% (-11.5%p)`로 급락함.

### 6.3 Exp 17 — $O(L)$ SDPA Hook 수치 정합성 & Wall-Clock Latency / VRAM (RTX 4090)
- **수치 정합성 (`N=20`):** 동일 forward 훅 `max_abs_diff = 6.83e-4` (Exact Match `95%`), SDPA vs Eager 간 `max_abs_diff = 0.0070`, **Spearman `0.9994`**, `keep=30%` 토큰 **Jaccard `0.9760`**.
- **길이별 프리필 벤치마크 (3 warmup + 10 runs):**

| Length | `SDPA_Vanilla` (ms / GB) | **`SDPA_OL_Hook`** (ms / GB) | **Hook Overhead (ms% / VRAM)** | `Eager_FullAttn` (ms / GB / Overhead) |
|---:|---:|---:|---:|---:|
| 1,024 | 50.77 ms / 11.853 GB | **52.20 ms / 11.857 GB** | **+2.82% / +4 MB** | 76.10 ms / 13.899 GB (+49.9%) |
| 2,048 | 103.92 ms / 11.975 GB | **108.17 ms / 11.984 GB** | **+4.09% / +9 MB** | 215.32 ms / 18.102 GB (+107.2%) |
| 4,096 | 239.25 ms / 12.221 GB | **239.88 ms / 12.238 GB** | **+0.26% / +17 MB** | **OOM** |
| 8,192 | 523.39 ms / 12.712 GB | **533.15 ms / 12.745 GB** | **+1.86% / +33 MB** | **OOM** |

- **실제 Edge Wall-Clock Latency (`N=50` 층화 추출, `Prefill 313.66 ms`, `CPU Probe 0.51 ms`, `CPU Compress 0.74 ms`, `Decode 22.25 ms/tok`):**
  - `m=64` (`799.25 ms`) → **`m=8` (`459.06 ms`, `-42.56%` Edge 지연 / `-70.24%` Decode 시간)**, `m=16` (`589.91 ms`, `-26.19%`), `m=2` (`337.84 ms`, `-57.73%`), `m=0` (`314.92 ms`, `-60.60%`).

### 6.4 Exp 18 — 외부 압축 베이스라인 비교 (`keep=30%`, 서버 토큰 `~10.3~10.4%`)

| Router | Method | 서버 토큰(%) | **압축 오버헤드** | 유효 Acc (`N=974`) | 오프로딩 Acc | **Ours 승/패 (McNemar p)** |
|---|---|---:|---:|---:|---:|---:|
| `m=64` | `Ext_LeadTail` (앞15%+뒤15%) | 10.40% | 0.57 ms | 0.5760 | 0.3010 | **57 / 30 (`p=0.0050`)** |
| `m=64` | `C0_base` | 10.43% | 0.61 ms | 0.5780 | 0.2977 | **54 / 26 (`p=0.0023`)** |
| `m=64` | **`Ext_LLMLingua2`** (`xlm-r-large`) | 10.27% | **261.20 ms** | 0.5821 | 0.3204 | **45 / 24 (`p=0.0154`)** |
| `m=64` | `Ext_Random` | 10.43% | 0.73 ms | 0.5832 | 0.3204 | **57 / 36 (`p=0.0375`)** |
| `m=64` | `Ext_Recency` | 10.42% | 0.78 ms | 0.5934 | 0.3560 | 45 / 35 (`p=0.3143`) |
| **`m=64`** | **`midlate:c_topk4` (Ours ★)** | **10.43%** | **0.59 ms** | **0.6057** | **0.3883** | **기준 (1위, LLMLingua-2 대비 443× 빠름)** |
| `m=8` | **`Ext_LLMLingua2`** (`xlm-r-large`) | 10.25% | **257.91 ms** | 0.5678 | 0.3172 | **59 / 29 (`p=0.0018`)** |
| `m=8` | `Ext_LeadTail` | 10.35% | 0.55 ms | 0.5739 | 0.3333 | **55 / 30 (`p=0.0088`)** |
| `m=8` | `Ext_Recency` | 10.36% | 0.75 ms | 0.5821 | 0.3560 | 49 / 31 (`p=0.0567`) |
| **`m=8`** | **`midlate:c_topk4` (Ours ★)** | **10.37%** | **0.57 ms** | **0.6006** | **0.4142** | **기준 (1위, LLMLingua-2 대비 452× 빠름)** |

### 6.5 Exp 19 — 외부 블랙박스 라우팅 베이스라인 비교 (5-seed `k=20` LOTO, `N=974`)

| Router | AUROC (valid) | ErrCap@30% | E2 Spearman | 추가 파라미터 / 지연 | **E2E Acc (`Full`)** | **E2E Acc (`topk4 k30`)** | 서버 토큰 (`k30`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `Random` | `0.4951±0.0223` | `0.2929±0.0259` | 0.070 | 0M / 0 ms | 0.5955 | 0.5842 | 9.10% |
| `R0_final_entropy` | `0.6183` | `0.3881` | 0.352 | 0M / 0 ms | 0.6057 | 0.5914 | 8.63% |
| `Route_Length_Heuristic` | `0.6604` | `0.4810` | 0.528 | 0M / 0 ms | 0.5986 | 0.5903 | **18.25%** |
| **`Route_BlackBox_Text`** (`bge-base`) | **`0.4828±0.0307`** | **`0.2967±0.0287`** | **-0.359** | **109.5M / +238 MB / +5.0 ms** | 0.6057 | 0.6016 | 8.22% |
| `SelfVerify_Pre` | `0.7262` | `0.4214` | 0.901 | 0M / **+388.0 ms** | 0.6037 | 0.5934 | 12.16% |
| `SelfVerify_Post` (`AutoMix`) | `0.7393` | `0.4786` | 0.808 | 0M / **+390.5 ms** | 0.6088 | 0.6006 | 11.79% |
| `probe_full (m=0)` (Ours) | `0.7022±0.0257` | `0.4176±0.0316` | 0.607 | **0.002M / +0.5 ms** | 0.5945 | 0.5852 | 11.68% |
| **`C_capF+output (m=8)` (Ours ★)** | `0.6756±0.0253` | `0.4257±0.0171` | 0.520 | **0.002M / 8tok Early-Exit** | **0.6211** | **0.6006** | **10.37%** |
| **`C_capF+output (m=64)` (Ours ★)** | `0.7193±0.0116` | `0.4681±0.0151` | 0.757 | **0.002M / Shared KV** | **0.6242** | **0.6057** | **10.43%** |

---

## 7. 산출물 및 재현 인덱스

| 항목 | 경로 |
|---|---|
| 3-Judge 검증 (`09`) | `results/reverse_analysis/qwen2.5-7b_judge_{llama3.1-8b,gemma2-9b}/summary.csv` |
| 2단계 E2E 기준선 (`11`) | `results/e2e_new_routing/e2e_system_summary_Qwen2.5-7B-Instruct_judge_Llama-3.1-8B-Instruct.csv` |
| 통제 실험 `Ctrl-A/B/C` (`12`) | `results/control_experiments/{ctrl_a_deltas,ctrl_bc_summary,ctrl_bc_family}.csv` |
| 축 A/B 통합 Ablation (`13a`/`13b`) | `results/zero_decode_ablation/{part0_zd_vs_cascade,partB_head_ablation,partA_and_AB_summary}.csv` |
| 2D Pareto & Early-Exit (`14a`/`14b`) | `results/pareto_frontier/{server_token_pareto_2d,early_exit_e2e_pareto,early_exit_5seed_routing}.csv` |
| 그래프 생성 스크립트 & 그림 (`15`) | `src/15_plot_report_figures.py` → `results/figures/fig{1,2,3}_*.{png,pdf}` |
| k-shot 스윕 & Evidence Recall (`16`) | `results/mechanism_analysis/{kshot_sweep_5seed,evidence_recall_by_family}.csv` |
| $O(L)$ SDPA Hook 벤치마크 (`17`) | `results/latency_benchmark/{sdpa_hook_equivalence.json,prefill_latency_vram_by_len.csv,edge_latency_early_exit_ms.csv}` |
| 외부 압축 베이스라인 (`18`) | `results/external_baselines/{compression_baselines_summary,compression_baselines_family}.csv` |
| 외부 라우팅 베이스라인 (`19`) | `results/external_baselines/{routing_baselines_5seed,routing_baselines_e2e}.csv` |

---

## 8. 다음 단계: RTX PRO 6000 (96GB) 70B 대형 서버 스케일업 계획

현재 Local(`Qwen2.5-3B`, `56.88%`) ↔ Server(`Qwen2.5-7B`, `65.61%`) 격차가 `+8.73%p`로 작아 라우팅·압축 이득의 절대 폭이 눌려 있습니다. **RTX PRO 6000 (96GB VRAM)**에서는 70B급 서버 모델(`Qwen/Qwen2.5-72B-Instruct-AWQ` / `INT4` 또는 `Llama-3.3-70B-Instruct` 4bit/FP8, ~40–48 GB VRAM)을 단일 GPU에서 직접 추론할 수 있습니다.

1. **이동할 최소 데이터:** GitHub 저장소(코드 + 결과 CSV/그림) + 로컬 추출 피처(`data/features_ext/qwen2.5-3b/`, `data/compression_scores/qwen2.5-3b_head_v3.pt`, `data/datasets/div_*.jsonl`)
2. **핵심 평가 매트릭스 (70B 서버 + 독립 Judge):**
   - `Local_SLM_Only` vs `Server_70B_Only (100% Full)`
   - 무압축 `Full_Context` Pareto 곡선 (`offload ∈ {10, 15, 20, 30, 50%}`)
   - 제안 Sweet Spot: **`C_capF+output (m=8, m=16, m=64)` + `midlate:c_topk4 (keep=30%, 40%)`**
   - 외부 대조군: `C0_base`, `Ext_LLMLingua2`, `Ext_LeadTail`, `R0_final_entropy`, `SelfVerify_Post`
3. **추가 SLM 일반화:** `Llama-3.1-8B` / `Phi-3.5-mini` 로컬 SLM → 70B 서버 확장 검증
