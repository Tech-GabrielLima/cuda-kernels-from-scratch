# Profiling: occupancy, roofline e Nsight Compute

Como **comprovar** com o profiler que cada otimização fez o que se esperava.
Tudo aqui é reproduzível com `scripts/profile_nsight.sh`.

---

## 1. Ocupação (occupancy)

**Occupancy** = warps residentes por SM ÷ máximo de warps por SM. Ela esconde
latência: enquanto uma warp espera a memória, o escalonador roda outra. É
limitada por três recursos por SM: **registradores**, **shared memory** e o
limite de blocos/warps do hardware.

Métrica no `ncu`:
```
sm__warps_active.avg.pct_of_peak_sustained_active   # achieved occupancy
```

O que observar nos kernels do GEMM:

| Kernel | Ocupação esperada | Leitura |
|---|---|---|
| naive / coalesced | alta | sobra recurso, mas o gargalo é memória — ocupação alta não ajuda |
| shared tiling | média/alta | limitada pela shared memory do bloco |
| register blocking | **mais baixa** | 64 acumuladores/thread gastam registradores |

> **A lição que vale ouro numa entrevista:** o register blocking fica **mais
> rápido com ocupação menor**. Isso porque ele troca paralelismo de warps
> (esconde latência de memória) por **paralelismo em nível de instrução** dentro
> da thread (mais FMAs independentes por leitura de smem). Quando o kernel é
> compute-bound, vazão de ALU > ocupação. "Maximizar ocupação" é um meio, nunca
> o objetivo.

Use o **Occupancy Calculator** embutido no Nsight Compute (seção *Occupancy*)
para ver qual recurso está limitando — ele mostra o "teto" por registradores vs
por shared memory.

---

## 2. Modelo roofline

O roofline plota desempenho (FLOP/s) vs intensidade aritmética (FLOP/byte). Há
dois tetos: a **banda de DRAM** (rampa inclinada) e o **pico de FLOPs** (platô).

Onde cada kernel deste repo deveria cair:

- **Reduções, softmax, layernorm, conv2d:** baixa intensidade → na **rampa de
  DRAM**. Sucesso = encostar no pico de banda (veja `%peak` nos CSVs e as linhas
  pontilhadas nos gráficos `*_bandwidth.png`).
- **GEMM naive/coalesced:** intensidade baixa (relê DRAM) → também na rampa, bem
  abaixo do potencial.
- **GEMM tiling → register blocking:** o tiling empurra a intensidade para a
  direita; o register blocking sobe até o **platô de FLOPs FP32**.
- **GEMM WMMA:** platô dos **Tensor Cores**, num patamar bem acima do FP32.

O Nsight Compute gera o roofline automaticamente na seção *GPU Speed Of Light*
(`--set full`). As métricas-chave de teto:
```
sm__throughput.avg.pct_of_peak_sustained_elapsed        # quão perto do pico de compute
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed  # quão perto do pico de DRAM
```
Regra de bolso: se *DRAM throughput* está alto e *compute* baixo → memory-bound
(otimize acesso/reúso). Se for o contrário → compute-bound (otimize a aritmética
/ use Tensor Cores).

---

## 3. As métricas que provam cada otimização

`scripts/profile_nsight.sh` coleta exatamente estas:

### Coalescing (v1 → v2)
```
l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio
```
É o número médio de *sectors* (32 B) por *request* de load global. Um acesso
perfeitamente coalescido de floats move 128 B = **4 sectors/request**. O kernel
naive, com a warp espalhada por 32 linhas, tende a **~32 sectors/request** (cada
thread puxa seu próprio sector). Ver esse número cair de ~32 → ~4 é a prova
direta de que o coalescing funcionou.

### Bank conflicts (shared memory)
```
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
```
Conta conflitos de bank nas leituras de shared memory. No layout dos kernels
`smem`/`register` esse contador deve ficar **baixo/zero** — se disparar, é sinal
de que o *stride* de acesso à smem colide nos 32 banks (o caso clássico é
indexar `smem[tid * 32]`, que põe todo mundo no mesmo bank).

### Throughput de compute e DRAM
```
sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
```
Conta a história do roofline kernel a kernel: o `register` deve ter
`sm__throughput` alto; as reduções/softmax, `dram_throughput` alto.

### Ocupação atingida
```
sm__warps_active.avg.pct_of_peak_sustained_active
```

---

## 4. Comandos

Tudo de uma vez (gera `results/*.ncu-rep` + timeline):
```bash
bash scripts/profile_nsight.sh 4096
```

Manualmente, um kernel específico com as métricas curadas:
```bash
ncu --kernel-name "regex:.*register.*" --launch-count 1 \
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/bench_gemm 4096
```

Relatório completo (todas as seções, roofline incluído), para abrir na UI:
```bash
ncu --set full -o results/gemm_full --kernel-name "regex:.*register.*" \
    --launch-count 1 ./build/bench_gemm 2048
ncu-ui results/gemm_full.ncu-rep
```

Timeline de alto nível (lançamentos, gaps, memcpy) com Nsight Systems:
```bash
nsys profile --stats=true -o results/gemm_timeline ./build/bench_gemm 4096
nsys-ui results/gemm_timeline.nsys-rep
```

> Dica: o binário foi compilado com `-lineinfo`, então o Nsight Compute consegue
> mapear cada métrica de volta para a **linha de código fonte** (visão *Source*),
> sem o custo de um build `-G` completo.

---

## 5. Checklist de interpretação

Ao analisar um relatório, responda nesta ordem:

1. **Memory- ou compute-bound?** Olhe *Speed Of Light* (compute% vs DRAM%).
2. Se memory-bound: **os acessos são coalescidos?** (sectors/request). **Dá pra
   reusar dados** em shared memory / registradores? (intensidade aritmética).
3. Se compute-bound: **dá pra reduzir instruções** por FLAP útil? Trocar FP32 por
   **Tensor Cores**? Há *bank conflicts* serializando a smem?
4. **O que limita a ocupação** (registradores vs smem)? E aumentar ocupação
   ajudaria, ou o gargalo é vazão de ALU?
