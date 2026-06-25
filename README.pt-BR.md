# cudakit — uma biblioteca de kernels CUDA escrita do zero

> **Idiomas:** [English](README.md) · **Português**

> GEMM, reduções, convolução 2D, softmax e layernorm implementados à mão em
> CUDA C++, **sem usar cuBLAS/cuDNN para a lógica central** — e medidos contra
> o cuBLAS para mostrar quão perto do hardware dá pra chegar.

Este projeto existe para responder uma pergunta de entrevista técnica de GPU:
*"você sabe por que `torch.matmul` é rápido, ou só sabe chamá-lo?"*. Cada kernel
é reescrito em versões sucessivas, e cada versão ataca **um gargalo específico
da arquitetura** (acesso à memória global, largura de banda da shared memory,
ocupação, bank conflicts, Tensor Cores). O cuBLAS aparece só como **régua**.

---

## TL;DR — o que tem aqui

| Operação | O que foi implementado | Técnica de GPU demonstrada |
|---|---|---|
| **GEMM** (`C = A·B`) | 5 versões: `naive → coalesced → shared-memory tiling → register blocking → Tensor Cores (WMMA)` | coalescing, tiling, blocking em registradores, mixed-precision FP16/FP32 |
| **Reduções** (soma, máx) | grid-stride + redução de bloco | `__shfl_down_sync` (warp shuffle), `atomicCAS` para `atomicMax(float)` |
| **Conv2D** | `naive` vs `tiled` (halo em shared memory) | constant memory, reúso de dados via shared memory |
| **Softmax** | safe softmax por linha | redução em warp/bloco, estabilidade numérica (`x - max`) |
| **LayerNorm** | normalização por linha + afim (γ, β) | redução de média/variância em duas passadas |

Tudo é validado contra implementações de referência em CPU
(`tests/test_correctness.cu`) e medido com um harness que escreve CSVs e gera
gráficos (GFLOP/s e GB/s vs o **pico teórico** da sua GPU).

---

## Por que isso impressiona

- **Não é um wrapper.** A matemática dos kernels é escrita na mão. O cuBLAS só é
  chamado no benchmark, como baseline a ser perseguido.
- **Mostra a *jornada*, não só o resultado.** As 5 versões do GEMM tornam
  visível o efeito isolado de cada otimização — exatamente o que um engenheiro
  de performance precisa raciocinar.
- **Mede contra o teto físico.** Os benchmarks reportam GFLOP/s e a % do pico
  teórico FP32 e da banda de DRAM da GPU, não números soltos.
- **É profilável.** Há scripts prontos de Nsight Compute/Systems mirando
  exatamente as métricas que explicam cada ganho (coalescing, bank conflicts,
  ocupação, throughput de DRAM).

---

## Estrutura do repositório

```
cudakit/
├── include/cudakit/        # API pública + helpers header-only
│   ├── common.cuh          #   checagem de erro, timer (cudaEvent), refs de CPU
│   ├── warp_reduce.cuh     #   primitivas de redução (warp shuffle)
│   ├── device_peak.cuh     #   estimativa de pico teórico (FP32 / banda)
│   ├── gemm.cuh  reduce.cuh  conv2d.cuh  softmax.cuh  layernorm.cuh
├── src/
│   ├── gemm/                # gemm_naive / coalesced / smem / register / wmma
│   ├── reduce/  conv2d/  softmax/  layernorm/
├── bench/                   # 1 driver por operação (mede + escreve CSV)
├── tests/                   # test_correctness.cu  +  device_info.cu
├── scripts/                 # run_benchmarks.sh, plot_results.py, profile_nsight.sh
├── docs/                    # OPTIMIZATIONS.md (o porquê)  +  PROFILING.md (Nsight)
├── results/                 # CSVs e PNGs gerados localmente (git-ignored)
├── CMakeLists.txt  Makefile
```

---

## Requisitos

- **GPU NVIDIA** com Compute Capability ≥ 6.0 (≥ **7.0** para a versão WMMA/Tensor Cores).
- **CUDA Toolkit ≥ 11.0** (usa `cublasGemmEx` com `CUBLAS_COMPUTE_32F`).
- CMake ≥ 3.24 (para autodetectar a arquitetura via `native`) **ou** `make`.
- Python 3 + `matplotlib` (só para os gráficos).
- Opcional: **Nsight Compute** (`ncu`) e **Nsight Systems** (`nsys`) para profiling.

---

## Como compilar e rodar

```bash
# 1) build (CMake detecta a arquitetura da sua GPU automaticamente)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) ver a GPU e seus picos teóricos
./build/device_info

# 3) checar correção (compara cada kernel com a referência de CPU)
./build/tests

# 4) rodar todos os benchmarks -> escreve results/*.csv
bash scripts/run_benchmarks.sh

# 5) gerar os gráficos -> results/*.png
python3 scripts/plot_results.py
```

Alternativa sem CMake:

```bash
make             # compila em ./bin (use ARCH=sm_86 se -arch=native falhar)
make info        # device_info
make test        # correção
make bench       # benchmarks
make plots       # gráficos
```

Profiling com Nsight (opcional):

```bash
bash scripts/profile_nsight.sh 4096     # gera results/*.ncu-rep e timeline nsys
```

---

## A jornada de otimização do GEMM

Esse é o núcleo do projeto. Multiplicar `C(M×N) = A(M×K)·B(K×N)` faz `2·M·N·K`
FLOPs lendo apenas `(M·K + K·N)` elementos — ou seja, é uma operação com
**altíssima intensidade aritmética em potencial**, mas a implementação ingênua
desperdiça quase toda ela em tráfego de memória. As cinco versões fecham esse
buraco passo a passo.

| Versão | Arquivo | O que muda | Gargalo que ataca |
|---|---|---|---|
| **v1 naive** | [gemm_naive.cu](src/gemm/gemm_naive.cu) | 1 thread por saída; `threadIdx.x → linha` | nada — é o baseline (acessos **não-coalescidos**) |
| **v2 coalesced** | [gemm_coalesced.cu](src/gemm/gemm_coalesced.cu) | remapeia threads p/ `threadIdx.x → coluna` | **coalescing**: a warp lê 128 B contíguos |
| **v3 shared tiling** | [gemm_smem.cu](src/gemm/gemm_smem.cu) | tiles de A e B em shared memory | **banda de DRAM**: reúsa cada elemento `BS×` |
| **v4 register blocking** | [gemm_register.cu](src/gemm/gemm_register.cu) | cada thread calcula um tile `8×8` em registradores | **banda da shared memory** (razão load:FMA cai p/ 1:4) |
| **v5 Tensor Cores** | [gemm_wmma.cu](src/gemm/gemm_wmma.cu) | WMMA `16×16×16`, FP16 in / FP32 acc | usa o **hardware dedicado** de matmul |

O **porquê** detalhado de cada passo (com os números de coalescing, o cálculo
da intensidade aritmética, o problema de **bank conflict** e o modelo de
register blocking) está em **[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)**.

Resumo de uma linha por versão:

- **v1 → v2 (coalescing):** mesma aritmética, só muda o mapeamento thread→dado.
  Na v1 as 32 threads de uma warp caem em 32 linhas diferentes (32 transações
  de memória); na v2 caem em 32 colunas contíguas (1 transação de 128 B). A
  eficiência de carga global salta de ~1/32 para ~1.
- **v2 → v3 (shared memory):** sem tiling, cada elemento de A/B é relido da DRAM
  uma vez por saída. Com um tile `BS×BS` em shared memory, ele é lido uma vez a
  cada `BS` saídas → a intensidade aritmética cresce ~`BS×` e o kernel sai da
  parede de banda de DRAM.
- **v3 → v4 (register blocking):** na v3 cada FMA ainda custa 2 leituras de
  shared memory. Fazendo cada thread computar um micro-tile `TM×TN=8×8` em
  registradores, gastam-se `TM+TN=16` leituras de smem para produzir `TM·TN=64`
  FMAs — razão load:FMA de **1:4**. Aqui o kernel finalmente vira *compute-bound*.
- **v4 → v5 (Tensor Cores):** os Tensor Cores executam um produto-acumulação
  de matriz `16×16×16` por instrução, em FP16 com acumulação FP32. É a precisão
  mista usada de verdade no treino/inferência de transformers.

### O que esperar dos números (ordens de grandeza)

> ⚠️ **Os números reais saem ao rodar `make bench` na sua GPU** — eles dependem
> do modelo (SMs, clock, banda). A tabela abaixo é **ilustrativa**, na ordem de
> grandeza típica reportada na literatura para GEMM FP32 em GPUs Ampere/Ada, só
> para você saber se o seu resultado está coerente. Não são medições deste
> repositório.

| Versão | % do cuBLAS SGEMM (típico) | Por quê |
|---|---|---|
| naive | ~1–3% | acesso não-coalescido domina tudo |
| coalesced | ~8–15% | resolve coalescing, mas ainda *DRAM-bound* |
| shared tiling | ~25–40% | reúso de dados; agora limitado por banda de smem |
| register blocking | ~60–80% | *compute-bound*; perto do cuBLAS sem Tensor Cores |
| WMMA vs cuBLAS-TC | ~50–70% | versão didática de TC; falta staging em smem p/ fechar o gap |

Atingir ~60–80% do cuBLAS com um kernel FP32 escrito à mão é o resultado
esperado para a parada em *register blocking* (o blog de referência do Simon
Boehm chega a ~93% com mais alguns passos: *vectorized loads*, *warptiling*,
*double buffering* — listados em "Próximos passos").

---

## As outras operações

### Reduções (soma, máximo) — [src/reduce/reduce.cu](src/reduce/reduce.cu)
Reduzir um vetor é o "hello world" do paralelismo em GPU bem feito. Em vez de
shared memory + `__syncthreads` a cada passo, usamos **warp shuffle**
(`__shfl_down_sync`): as 32 lanes de uma warp trocam registradores direto pelo
*register file*, sem smem e sem barreira. O padrão é: *grid-stride loop* →
redução intra-warp → 1 parcial por warp na smem → redução das parciais na warp 0
→ `atomicAdd`/`atomicMax` no resultado global. Como não existe `atomicMax` nativo
para `float`, ele é construído com `atomicCAS` sobre o padrão de bits. Reduções
são **memory-bound**, então o benchmark reporta **GB/s vs o pico de DRAM**.

### Convolução 2D — [src/conv2d/conv2d.cu](src/conv2d/conv2d.cu)
Duas versões: `naive` (1 thread por pixel de saída, filtro em **constant
memory** — cacheado e *broadcast* para a warp) e `tiled`, que carrega o tile de
entrada **+ halo** em shared memory uma única vez por bloco. Na naive cada pixel
de entrada é relido `R×S` vezes da DRAM; na tiled, ~1 vez. O ganho da tiled
**cresce com o tamanho do filtro** — visível no gráfico `conv2d_gflops.png`.

### Softmax — [src/softmax/softmax.cu](src/softmax/softmax.cu)
Softmax *safe* por linha (1 bloco = 1 linha). Três passadas leves usando as
reduções de warp: (1) máximo da linha, (2) `Σ exp(x − max)`, (3) escrita de
`exp(x − max) / Σ`. Subtrair o máximo antes do `exp` é o que evita *overflow*
para `+inf` com logits grandes — a diferença entre a softmax "de livro" e a que
roda em produção.

### LayerNorm — [src/layernorm/layernorm.cu](src/layernorm/layernorm.cu)
Normalização por linha com parâmetros afins (γ, β) opcionais. Média e variância
saem de duas reduções de bloco. Uso a formulação de **duas passadas**
(`var = E[(x−μ)²]`) em vez do atalho `E[x²]−E[x]²`: custa uma releitura da linha,
mas é muito mais estável numericamente (o atalho sofre cancelamento catastrófico
para entradas de magnitude grande).

---

## Resultados e benchmarks

O harness (`scripts/run_benchmarks.sh`) roda todos os drivers e escreve CSVs em
`results/`. `scripts/plot_results.py` transforma os CSVs em PNGs:

| Arquivo | Conteúdo |
|---|---|
| `results/gemm_gflops.png` | GFLOP/s vs tamanho, por kernel, com a linha do **pico FP32 teórico** |
| `results/gemm_pct_cublas.png` | % do cuBLAS atingida por cada versão no maior tamanho |
| `results/reduce_bandwidth.png` | GB/s das reduções vs o **pico de banda de DRAM** |
| `results/conv2d_gflops.png` | naive vs tiled, por configuração de imagem/filtro |
| `results/transformer_bw.png` | banda efetiva de softmax e layernorm |

Esquema dos CSVs (para reanálise):

```
gemm.csv      : kernel,M,N,K,time_ms,gflops,pct_peak,pct_cublas
reduce.csv    : op,n,time_ms,gbps,pct_peak,abs_err
conv2d.csv    : kernel,H,W,R,S,time_ms,gflops
softmax.csv   : rows,cols,time_ms,gbps,pct_peak,max_abs
layernorm.csv : rows,cols,time_ms,gbps,pct_peak,max_abs
```

O **pico teórico** usado como referência vem de `device_info` /
`include/cudakit/device_peak.cuh`:

```
Pico FP32 (GFLOP/s) = 2 × (núcleos FP32/SM) × (nº de SMs) × clock_boost(GHz)
Pico de DRAM (GB/s) = 2 × clock_mem(Hz) × (largura_do_bus / 8)
```

(O fator 2 do FP32 é o FMA; o da DRAM é a transferência *double data rate*.)

> **Nota de honestidade:** este repositório foi escrito e revisado, mas os
> números finais precisam ser gerados **na sua GPU** — não incluo medições
> fabricadas. Rode os passos 4–5 acima e os gráficos/CSVs aparecem em
> `results/`. Os intervalos da seção do GEMM servem só de sanidade.

---

## Análise de performance (occupancy, banda, Nsight)

O documento **[docs/PROFILING.md](docs/PROFILING.md)** mostra:

- como ler **achieved occupancy** e por que mais ocupação nem sempre é melhor
  (o register blocking *baixa* a ocupação de propósito e fica mais rápido);
- o modelo **roofline**: por que reduções/softmax/layernorm devem encostar na
  banda de DRAM, e GEMM grande deve encostar no pico de FLOPs;
- as métricas exatas do `ncu` que comprovam cada otimização:
  - **coalescing** → `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`
    (cai de ~32 para ~4 sectors/request entre v1 e v2);
  - **bank conflicts** → `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`;
  - **throughput de compute/DRAM** → `sm__throughput...` e `gpu__dram_throughput...`;
  - **ocupação** → `sm__warps_active.avg.pct_of_peak_sustained_active`.

`scripts/profile_nsight.sh` já dispara o `ncu` com essas métricas para cada
kernel do GEMM e gera um timeline com o `nsys`.

---

## Limitações e próximos passos

Honestidade técnica também conta numa entrevista. O que **ainda não** está aqui:

- GEMM só com `alpha=1, beta=0`; v4/v5 exigem dimensões múltiplas de 128/16.
- A versão WMMA é a didática (carrega fragmentos direto da global memory). Para
  fechar o gap com o cuBLAS-TC faltam: *staging* dos tiles em shared memory,
  múltiplos fragmentos por warp e *double buffering*.
- Caminhos para chegar perto de 90%+ do cuBLAS em FP32: **vectorized loads**
  (`float4`), **warptiling**, **double/triple buffering** do pipeline de smem,
  e *autotuning* dos parâmetros de tile.
- Conv2D é *single-channel*; o passo natural é NCHW multi-canal e/ou im2col+GEMM.

---

## Referências

- S. Boehm — *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*.
- NVIDIA — *CUDA C++ Programming Guide* (coalescing, shared memory, bank conflicts).
- NVIDIA — *Warp-Level Primitives* (`__shfl_*_sync`).
- NVIDIA — *Nsight Compute* Kernel Profiling Guide (métricas e seções).
- M. Harris — *Optimizing Parallel Reduction in CUDA*.

---

*Código de host/CPU e comentários em inglês (convenção); este README e a doc em
português. Licença MIT — veja [LICENSE](LICENSE).*
