# batch_split_test — 배치 분할 overhead / 선점이득 측정

## 왜 이걸 재나

드론 멀티카메라 시나리오:
- **진행방향 카메라 1대** = 고우선(latency-critical), 개별 처리.
- **측면 카메라 N대** = best-effort, `batch=N`으로 GPU에 묶어 throughput 확보.

문제: `batch=N` 커널은 **한 번 launch되면 선점이 안 된다.** 진행방향 카메라가
그 사이 도착하면 최대 `T(N)`만큼 막힌다(priority inversion).

가설: batch를 **sub-batch `s`로 쪼개** 여러 번 Invoke하면 조각 경계가 선점점이 되어
최악 blocking이 `T(s)`로 줄어든다. 대신 launch가 늘어 총시간이 늘어난다(= **분할 overhead**).

이건 RT 용어로 **limited-preemptive scheduling(fixed preemption points)**를
**batch 차원**에 적용한 것. 기존 연구(LaLaRAND/GPES)는 layer(깊이)축으로 쪼갰고,
batch축으로 쪼갠 선행은 아직 못 찾음 → 이 실험이 그 빈자리의 손익 곡선을 실측으로 채운다.

## 무엇을 출력하나

1. `t(s)` — sub-batch `s` 1회 Invoke 시간 (warmup 후 다회 평균 + stddev)
2. affine 적합 `t(s) ≈ a + b·s` — `a` = 쪼갤 때마다 더 내는 **고정 launch 오버헤드** 추정
3. 손익표 — 총 작업량 `T`를 sub-batch `s`로 처리할 때:
   - `총시간 = ceil(T/s)·t(s)`
   - `overhead = 총시간 − t(T)` (통짜 대비 손해)
   - `max_block = t(s)` (고우선 카메라 최악 blocking = 선점이득)

`batch_split.csv`로도 저장(plot용).

## 빌드

상위 `../tensorflow` 소스를 쓴다(다른 실험과 동일). GPU delegate ON, XNNPACK OFF.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 실행

```bash
# 측면 3대(T=3)를 sub-batch 1·2·3으로 쪼갰을 때 손익
./build/batch_split_test ../models/mobilenet_v2_full.tflite --total 3 --runs 20 --max 8
```

- `--total N` : 측면 카메라 수(기본 3)
- `--runs R`  : warmup 후 측정 반복(기본 20)
- `--max M`   : `t(s)` 스윕 상한(기본 8, affine 적합 점 확보용)

## 읽는 법

- `s = T` (통짜): overhead 0, 하지만 `max_block` 최대 → 고우선 카메라 가장 많이 막힘.
- `s = 1`: 선점 최강(`max_block` 최소), 하지만 overhead 최대 → batching 이득 소멸.
- 고우선 카메라의 **허용 blocking(deadline)**이 정해지면, `max_block ≤ 허용치`를 만족하는
  **가장 큰 s**가 최적(= overhead 최소). 이 교차점이 이 실험의 결론.

## TODO (다음 단계)

- [ ] layer축(stage) × batch축(sub-batch) **2D 선점 격자**로 확장.
- [ ] 실제 고우선 task를 동시 주입해 측정된 `max_block`이 응답시간에 그대로 나타나는지 검증.
- [ ] 경계 텐서 fp16 다운캐스트 시 overhead 변화(저비용 부스터).
