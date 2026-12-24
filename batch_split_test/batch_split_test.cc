// ============================================================================
//  배치 분할 overhead 측정 (batch_split_test.cc)
//
//  문제의식:
//    측면 카메라 N대를 batch=N으로 GPU에 통째 Invoke하면 처리량은 최대지만,
//    그 커널이 끝날 때까지 선점이 안 돼 → 고우선(진행방향) 카메라가 최대 T(N)만큼 막힌다.
//    batch를 sub-batch(s)로 쪼개 여러 번 Invoke하면 조각 경계가 '선점점'이 되어
//    최대 blocking이 T(s)로 줄지만, launch가 늘어 총시간은 늘어난다(= 분할 overhead).
//
//  이 도구가 재는 것:
//    (1) t(s) = sub-batch 크기 s 1회 Invoke 시간 (warmup 후 다회 평균 + stddev)
//    (2) t(s) ≈ a + b·s 로 affine 적합 → a = '쪼갤 때마다 더 내는 고정 overhead' 추정
//    (3) 총 작업량 T를 sub-batch s로 처리할 때의 손익표:
//          총시간   = ceil(T/s)·t(s)
//          overhead = 총시간 − t(T)          (통짜 대비 손해)
//          max_block= t(s)                   (고우선 카메라 최악 blocking = 선점이득)
//
//  라벨-측정 일치 원칙(기존 memcpy_test 버그 교훈): 여기서 재는 건 순수 GPU Invoke 벽시계.
//
//  사용법: batch_split_test <m.tflite> ... [--runs 20] [--total 3] [--max 8]
// ============================================================================
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <memory>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/delegates/gpu/delegate.h"

static std::string BaseName(const std::string& p){ size_t s=p.find_last_of("/\\"); return s==std::string::npos?p:p.substr(s+1); }
static double NowMs(){ return std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); }
static void FillZero(tflite::Interpreter* it){ for(int i:it->inputs()){ auto*t=it->tensor(i); if(t&&t->data.raw) std::memset(t->data.raw,0,t->bytes);} }

struct Stat { double mean=-1, sd=0; };

// batch=s GPU 인터프리터를 세워 1회 Invoke 시간을 warmup 후 runs회 측정.
// 실패(배치 미지원 등) 시 mean<0.
static Stat MeasureInvoke(const tflite::FlatBufferModel& m, int s, int runs) {
  Stat out;
  tflite::ops::builtin::BuiltinOpResolver r;
  std::unique_ptr<tflite::Interpreter> it;
  tflite::InterpreterBuilder b(m, r); b.SetNumThreads(1);
  if (b(&it) != kTfLiteOk || !it) return out;
  int in = it->inputs()[0];
  TfLiteTensor* t = it->tensor(in);
  if (!t || !t->dims || t->dims->size < 1) return out;
  std::vector<int> dims(t->dims->data, t->dims->data + t->dims->size);
  dims[0] = s;                                   // batch 차원 교체
  if (it->ResizeInputTensor(in, dims) != kTfLiteOk) return out;
  TfLiteGpuDelegateOptionsV2 o = TfLiteGpuDelegateOptionsV2Default();
  o.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_SUSTAINED_SPEED;
  TfLiteDelegate* d = TfLiteGpuDelegateV2Create(&o);
  if (it->ModifyGraphWithDelegate(d) != kTfLiteOk) { TfLiteGpuDelegateV2Delete(d); return out; }
  if (it->AllocateTensors() != kTfLiteOk) { TfLiteGpuDelegateV2Delete(d); return out; }
  FillZero(it.get());
  for (int i = 0; i < 5; ++i) if (it->Invoke() != kTfLiteOk) { TfLiteGpuDelegateV2Delete(d); return out; }
  std::vector<double> ts; ts.reserve(runs);
  for (int i = 0; i < runs; ++i) { double t0 = NowMs(); if (it->Invoke()!=kTfLiteOk){TfLiteGpuDelegateV2Delete(d);return out;} ts.push_back(NowMs()-t0); }
  it.reset(); TfLiteGpuDelegateV2Delete(d);
  double sum=0; for(double x:ts) sum+=x; out.mean=sum/ts.size();
  double v=0; for(double x:ts) v+=(x-out.mean)*(x-out.mean); out.sd=std::sqrt(v/ts.size());
  return out;
}

int main(int argc, char* argv[]) {
  int runs = 20, total = 3, maxb = 8;
  std::vector<std::string> models;
  for (int i=1;i<argc;++i){
    if(!std::strcmp(argv[i],"--runs")&&i+1<argc) runs=atoi(argv[++i]);
    else if(!std::strcmp(argv[i],"--total")&&i+1<argc) total=atoi(argv[++i]);
    else if(!std::strcmp(argv[i],"--max")&&i+1<argc) maxb=atoi(argv[++i]);
    else models.push_back(argv[i]);
  }
  if (models.empty()){ fprintf(stderr,"Usage: %s <m.tflite> ... [--runs 20] [--total 3] [--max 8]\n",argv[0]); return 1; }
  if (maxb < total) maxb = total;

  FILE* csv = fopen("batch_split.csv","w");
  if (csv) fprintf(csv,"model,sub_batch,invoke_ms,sd_ms\n");

  for (auto& path : models) {
    auto m = tflite::FlatBufferModel::BuildFromFile(path.c_str());
    if (!m){ fprintf(stderr,"load fail %s\n",path.c_str()); continue; }
    std::string name = BaseName(path);
    printf("\n=== %s  (total=%d, runs=%d) ===\n", name.c_str(), total, runs);

    // (1) t(s) 측정: s = 1..maxb
    std::vector<double> ts(maxb+1, -1), sd(maxb+1, 0);
    printf("  [t(s): sub-batch 1회 Invoke]\n");
    printf("  %4s | %10s | %8s\n","s","invoke(ms)","sd");
    for (int s=1; s<=maxb; ++s) {
      Stat st = MeasureInvoke(*m, s, runs);
      ts[s]=st.mean; sd[s]=st.sd;
      if (st.mean<0) { printf("  %4d |   (batch %d 미지원/실패)\n", s, s); continue; }
      printf("  %4d | %10.3f | %8.3f\n", s, st.mean, st.sd);
      if (csv) fprintf(csv,"%s,%d,%.4f,%.4f\n", name.c_str(), s, st.mean, st.sd);
    }

    // (2) affine 적합 t(s)=a+b·s (측정된 점만 최소제곱)
    {
      int n=0; double sx=0,sy=0,sxx=0,sxy=0;
      for (int s=1;s<=maxb;++s) if(ts[s]>=0){ ++n; sx+=s; sy+=ts[s]; sxx+=1.0*s*s; sxy+=1.0*s*ts[s]; }
      if (n>=2) {
        double den = n*sxx - sx*sx;
        double b = den!=0 ? (n*sxy - sx*sy)/den : 0;
        double a = (sy - b*sx)/n;
        printf("  [affine] t(s) ~= %.3f + %.3f*s  (a=launch 고정비 추정, ms)\n", a, b);
      }
    }

    // (3) 손익표: total=T 를 sub-batch s로 처리
    double mono = (total<=maxb)? ts[total] : -1;
    printf("  [분할 손익: T=%d 처리]\n", total);
    printf("  %4s | %6s | %10s | %10s | %8s | %10s\n",
           "s","chunks","total(ms)","overhead","ovh%","max_block");
    for (int s=1; s<=total; ++s) {
      if (ts[s]<0) { printf("  %4d |   (t(%d) 측정실패)\n", s, s); continue; }
      int chunks = (total + s - 1)/s;            // ceil(T/s)
      double tot = chunks * ts[s];               // 순차 처리 총시간(조각마다 1 Invoke)
      double ovh = (mono>=0)? tot - mono : NAN;
      double ovhp = (mono>0)? 100.0*ovh/mono : NAN;
      printf("  %4d | %6d | %10.3f | %+10.3f | %7.1f%% | %10.3f\n",
             s, chunks, tot, ovh, ovhp, ts[s]);
    }
    printf("  해석: s=%d(통짜)=overhead 0·max_block 최대, s=1=선점 최강·overhead 최대.\n", total);
  }
  if (csv) fclose(csv);
  printf("\n[csv] batch_split.csv 저장 (plot용)\n");
  return 0;
}
