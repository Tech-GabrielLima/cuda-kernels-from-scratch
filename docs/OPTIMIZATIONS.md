# Por que cada otimização funciona

Este documento explica, com os números por trás, **por que** cada versão dos
kernels é mais rápida que a anterior. A ideia é mostrar o raciocínio de
performance, não só o código.

Antes de tudo, dois conceitos que voltam o tempo todo:

- **Intensidade aritmética** = FLOPs / bytes lidos da DRAM. Define se um kernel é
  *memory-bound* (limitado por banda) ou *compute-bound* (limitado por FLOPs).
- **Modelo roofline**: `desempenho ≤ min(pico_de_FLOPs, intensidade × banda)`.
  Otimizar é empurrar a intensidade para a direita até bater no teto de FLOPs.

---

## GEMM

`C(M×N) = A(M×K) · B(K×N)` faz `2·M·N·K` FLOPs. Numa matriz `N³`, são `2N³`
FLOPs para `~2N²` elementos de entrada → o **potencial** de reúso é `O(N)`. Todo
o jogo do GEMM é capturar esse reúso.

### v1 → v2: coalescing de memória global

A DRAM da GPU é acessada em **transações de 32/64/128 bytes**. Quando as 32
threads de uma warp acessam 32 `float` *contíguos* e alinhados, o hardware junta
tudo em **uma** transação de 128 B (acesso *coalescido*). Quando elas acessam
endereços espalhados, vira **uma transação por thread** — até 32× mais tráfego
para os mesmos dados.

- **v1 (naive):** `threadIdx.x → linha de C`. As 32 threads de uma warp (com
  `threadIdx.x` consecutivo) caem em 32 **linhas** diferentes. As leituras de
  `A[row*K + k]` ficam a `K` floats de distância entre threads, e a escrita de
  `C[row*N + col]` a `N` floats → totalmente não-coalescido.
- **v2 (coalesced):** linearizamos o bloco e derivamos `(row, col)` de modo que
  `threadIdx.x → coluna`. Agora a warp lê `B[k*N + col … col+31]` e escreve
  `C[row*N + col … col+31]` como **um** bloco contíguo; `A[row*K + k]` é o mesmo
  endereço para todas as 32 threads (*broadcast* barato).

> **Aritmética idêntica, só mudou o mapeamento thread→dado.** A eficiência de
> carga global vai de ~1/32 para ~1. No Nsight, a métrica
> `l1tex__average_t_sectors_per_request_..._op_ld.ratio` cai de ~32 para perto
> de 4 (1 sector = 32 B; 128 B = 4 sectors por request, o ideal).

Mesmo coalescido, o kernel ainda relê A e B da DRAM uma vez **por saída** →
intensidade aritmética ~`1/4` FLOP/byte. Continua *memory-bound*.

### v2 → v3: shared-memory tiling

Shared memory é uma SRAM on-chip, ~100× mais rápida que a DRAM e gerenciada pelo
programador. A ideia clássica do *blocked GEMM*:

1. o bloco carrega um tile `BS×BS` de A e de B da DRAM para a shared memory;
2. `__syncthreads()`;
3. cada thread acumula seu produto parcial **lendo da shared memory**;
4. desliza para o próximo tile em K.

Com `BS = 32`, cada elemento carregado da DRAM é reusado por `BS = 32` threads
antes de ser descartado → o tráfego de DRAM cai ~`32×` e a intensidade
aritmética sobe na mesma proporção. O kernel sai da parede de banda de DRAM.

**Bank conflicts (o detalhe que separa quem entende de quem decorou).** A shared
memory é dividida em **32 banks**; floats consecutivos caem em banks
consecutivos. Se duas threads da mesma warp acessam endereços *diferentes* no
*mesmo* bank, os acessos são **serializados** (um *N-way bank conflict* custa N×).
Acessar o mesmo endereço, por outro lado, é *broadcast* gratuito. No nosso
layout (`threadIdx.x → coluna`):

- `Bs[k][tx]`: `tx` consecutivo → banks consecutivos → **0 conflitos**;
- `As[ty][k]`: índice independente de `tx` → todas as threads da warp leem o
  mesmo endereço → **broadcast**, sem conflito.

Por isso o tile é indexado nessa ordem, e não na transposta.

### v3 → v4: register blocking (o salto que vira compute-bound)

Na v3, **cada FMA ainda custa 2 leituras de shared memory** (`As` e `Bs`). A
shared memory tem banda finita; em matriz grande, o kernel passa a ser limitado
por **banda de shared memory**, não mais por DRAM.

A saída é dar mais trabalho a cada thread e reaproveitar dados em
**registradores** (o nível de memória mais rápido que existe). Cada thread passa
a computar um micro-tile `TM×TN = 8×8` de C:

- no loop interno de K, a thread carrega `TM` valores de A e `TN` valores de B da
  shared memory para registradores → `TM + TN = 16` leituras;
- com esses registradores, produz `TM × TN = 64` FMAs.

A razão **leituras de smem : FMAs** despenca de `2:1` (v3) para `16:64 = 1:4`.
Agora as ALUs ficam ocupadas fazendo conta, não esperando memória → o kernel
finalmente encosta no **pico de FLOPs FP32**.

Configuração usada: `BM=BN=128, BK=8, TM=TN=8` → 256 threads/bloco, cada uma
dona de um tile `8×8`, com `As` (128×8) e `Bs` (8×128) em shared memory.

> **Contra-intuição importante:** os 64 acumuladores + os registradores de A/B
> aumentam o uso de registradores por thread, o que **reduz a ocupação**
> (menos warps residentes por SM). E mesmo assim fica mais rápido — porque o
> gargalo deixou de ser latência de memória (que a ocupação esconde) e passou a
> ser vazão de ALU. É o exemplo canônico de "ocupação não é a métrica final".

### v4 → v5: Tensor Cores (WMMA)

A partir de Volta (SM 7.0), cada SM tem **Tensor Cores**: unidades que executam
um `D = A·B + C` de blocos `16×16×16` por instrução, com A,B em FP16 e
acumulação em FP32. O pico de FLOPs dos Tensor Cores é **várias vezes** o dos
CUDA cores FP32 — é o que torna o treino de redes modernas viável.

A API WMMA expõe isso em nível de **warp**: `load_matrix_sync` /
`mma_sync` / `store_matrix_sync` operam sobre *fragments* (a porção do tile que
cada lane guarda). Aqui cada warp é dona de um tile `16×16` de C e percorre K em
passos de 16, somando no acumulador FP32.

Esta é a versão **didática** (carrega fragments direto da global memory). Para
chegar perto do cuBLAS-TC faltam: *staging* dos tiles em shared memory, vários
fragments por warp, e *double buffering* — listados em "Próximos passos" no
README.

---

## Reduções — warp shuffle

Reduzir (somar/maximizar) é *memory-bound*: você lê N elementos e produz 1, então
o teto é a **banda de DRAM**. O trabalho de otimização é (a) garantir leitura
coalescida e (b) tornar a redução intra-bloco barata.

A abordagem clássica usa shared memory + `__syncthreads()` em árvore. A moderna
usa **warp shuffle** (`__shfl_down_sync`): as 32 lanes de uma warp trocam
registradores **diretamente pelo register file**, sem tocar em shared memory e
sem barreira. Uma redução de warp são `log2(32) = 5` shuffles.

A redução completa do bloco fica:

```
grid-stride loop (coalescido)  →  parcial por thread
warpReduce (5 shuffles)        →  1 valor por warp
1 parcial por warp na smem     →  warpReduce na warp 0  →  total do bloco
atomicAdd / atomicMax global   →  resultado
```

Como **não existe `atomicMax` nativo para `float`**, ele é implementado com
`atomicCAS` sobre a representação em `int` (comparando via `fmaxf`) — um truque
que vale para todos os floats, inclusive negativos.

---

## Conv2D — constant memory + reúso por shared memory

Numa convolução `R×S` *valid*, cada pixel de entrada participa de até `R×S`
janelas de saída. A versão **naive** relê esse pixel da DRAM uma vez por janela.

- **Filtro em constant memory:** o filtro é read-only e acessado de forma
  **uniforme** por todas as threads de uma warp — o caso ideal da *constant
  cache*, que faz *broadcast* de um valor para a warp inteira em 1 acesso.
- **Tiled:** cada bloco carrega seu tile de entrada **+ o halo** (a borda extra
  necessária para as janelas das bordas) em shared memory **uma vez**, e então
  todas as suas threads leem da smem. O tráfego de DRAM cai de `~R×S` leituras
  por pixel para `~1`.

O ganho da versão tiled **cresce com o tamanho do filtro** (mais reúso a
capturar) — exatamente o que o gráfico `conv2d_gflops.png` mostra ao comparar
3×3, 5×5 e 7×7.

---

## Softmax e LayerNorm — reduções por linha + estabilidade numérica

Ambas são *row-wise* (1 bloco = 1 linha) e dominadas pelas reduções de bloco já
descritas. O ponto técnico não é só performance, é **correção numérica**:

- **Softmax (safe):** calcular `exp(x)` direto estoura para `+inf` com logits
  grandes. Subtraindo o máximo da linha antes — `exp(x − max)` — todos os
  expoentes ficam em `(0, 1]`, e o resultado é matematicamente idêntico
  (`softmax(x) = softmax(x − c)`). É a versão usada em qualquer transformer real.
- **LayerNorm:** uso a variância em **duas passadas** (`E[(x−μ)²]`) em vez do
  atalho de uma passada `E[x²] − E[x]²`. O atalho sofre **cancelamento
  catastrófico** quando a média é grande comparada ao desvio: dois números
  grandes e quase iguais subtraídos em FP32 perdem quase todos os dígitos
  significativos. A passada extra custa uma releitura da linha (barato, já está
  em cache) e troca isso por estabilidade.

Como são *memory-bound*, o benchmark reporta **GB/s vs o pico de DRAM**: o alvo é
ler `x` e escrever `y` na velocidade máxima da memória.
