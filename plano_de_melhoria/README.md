# Plano de melhoria

Sugestões para o modelo **aprender**. Cada arquivo trata de uma mudança.

## Status (26/11/2026)

Implementado em `tank_rl_v2/` (o `tank_rl/` original não mudou):

| Item | Onde |
| --- | --- |
| 01 avaliação e métricas | `rl/evaluate.py`, `train_ppo.py` (CSVs em `logs/<run>/`, `best.pt`/`last.pt`) |
| 02 gamma por passo do mundo, trajetória por tanque | `rl/buffer.py` |
| 03 crítico e GAE | `models/base.py` (`policy_value`), `rl/buffer.py` |
| 04 PPO em lote | `train_ppo.py`, `rl/rounds.py` (3 tanques numa chamada) |
| 05 estabilidade | `models/base.py` (saída inicial uniforme), recipe (`entropy_coef`, `target_kl`) |
| 06 máscara de ações | `models/masking.py` (`model.mask_actions`) |
| 07 currículo | `rl/opponents.py` |
| 08 CNN | `models/cnn_policy_net.py`, `recipes/ppo_cnn.yaml` |
| 11 cabeças mover/atirar | `models/base.py` (`model.action_head: factored`) |

Fora por enquanto: 09 (imitação) e 12 (self-play), que dependem de confirmar
com o professor e de ter um agente que já vence; 10 (recompensa extra), que é
decisão do time.

Diferenças em relação ao texto dos itens:

- **GPU compartilhada:** cada chamada à rede custa ~55 ms, qualquer que seja o
  lote. Por isso a coleta decide os 3 tanques de um passo do mundo numa chamada
  só (`rl/rounds.py`), usa 48 ambientes x 32 passos do mundo e avalia todos os
  adversários num lote só.
- **Política antiga recalculada:** antes das épocas, o `logp` antigo é
  recalculado com a política atual. Isso cobre as poucas decisões que ficam
  abertas de um lote para o outro.
- **Checkpoints antigos:** `checkpoints/mlp.pt` e `policy_net.pt` não carregam
  mais nos modelos novos, porque as cabeças mudaram de nome. Os originais
  continuam em `tank_rl/`.

## O que não muda

- `arena/` (repositório do curso);
- `tankgrid/` (motor: regras, mapa, observação `(41,15,15)`, 81 ações, bots);
- o contrato do agente: `act(obs) -> int` de 0 a 80.

Tudo é feito em `train.py`, `models/`, `recipes/` e `agent.py`.

## Diagnóstico de hoje

Medido em 26/11/2026 com os checkpoints de 300 episódios, em CPU, 20 partidas
por linha contra o bot `heuristic`. O agente azul amostra as ações.

| Quem joga de azul | Vitórias | Retorno médio | Placar (nós x eles) | XP por partida | Entropia (máx. 4,39) |
| --- | --- | --- | --- | --- | --- |
| Sorteio uniforme | 0% | -4,63 | 0 x 372 | 46 | 4,39 |
| `policy_net.pt` | 0% | -4,89 | 0 x 396 | 56 | 4,37 |
| `mlp.pt` | 0% | -4,56 | 0 x 355 | 0 | 0,0004 |
| Bot heurístico (referência) | 45% | -0,55 | 306 x 401 | 509 | n/a |

Contra o bot `random`, 60 partidas por linha:

| Quem joga de azul | Vitórias | Retorno médio | Placar (nós x eles) | XP por partida |
| --- | --- | --- | --- | --- |
| Sorteio uniforme | 35% | -0,28 | 124 x 157 | 217 |
| `policy_net.pt` | 53% | +0,97 | 224 x 179 | 296 |
| `mlp.pt` | 0% (58% de empates) | -1,29 | 0 x 87 | 0 |

Leitura:

- **`policy_net` aprendeu muito pouco**: a entropia é quase a de um sorteio e
  contra o `heuristic` não há ganho. Contra o `random` fica acima do sorteio, uma
  diferença modesta para essa amostra.
- **`mlp` colapsou**: escolheu a ação 67 (anda para S, atira para NO) em
  praticamente 100% das decisões, não importa o que veja. Faz 0 de XP, menos que
  o sorteio. A probabilidade ficou em ~1, o gradiente sumiu e o treino parou.
- **Há muito espaço para melhorar**: o bot de regras jogando de azul vence 45%
  contra o `heuristic` e faz 306 pontos em média.

## Causas prováveis no treino

1. `gamma = 0,99` é aplicado por **decisão** (3 por passo do mundo). A vitória,
   no fim de ~780 decisões, chega ao começo multiplicada por 0,0004.
2. Não há baseline: contra o `heuristic` os retornos são quase sempre negativos.
3. Um ajuste por partida: 300 partidas são só 300 ajustes, com muito ruído.
4. Contra o `heuristic` o azul quase nunca pontua, então há pouco sinal que
   diferencie uma ação boa de uma ruim.

São as suspeitas a partir do código e das medições. Cada uma ainda precisa ser
confirmada mudando uma coisa por vez.

## Ordem sugerida

| # | Arquivo | Tipo | Esforço | Depende de |
| --- | --- | --- | --- | --- |
| 01 | [Avaliação e métricas](01_avaliacao_e_metricas.md) | treino | baixo | nada |
| 02 | [Gamma por passo do mundo e trajetória por tanque](02_gamma_e_trajetoria_por_tanque.md) | treino | médio | 01 |
| 03 | [Crítico e GAE](03_critico_e_gae.md) | treino + arquitetura | médio | 02 |
| 04 | [PPO com várias partidas em paralelo](04_ppo_em_lotes.md) | treino | médio | 03 |
| 05 | [Estabilidade contra colapso](05_estabilidade_e_entropia.md) | treino | baixo | 01 |
| 06 | [Máscara de ações](06_mascara_de_acoes.md) | arquitetura | baixo | nada |
| 07 | [Currículo de adversários](07_curriculo_de_adversarios.md) | treino | baixo | 01, 04 |
| 08 | [CNN compacta](08_cnn_compacta.md) | arquitetura | médio | nada |
| 09 | [Imitar o bot heurístico](09_imitacao_do_heuristico.md) | treino | médio | 03, 06 |
| 10 | [Recompensa de treino](10_recompensa_de_treino.md) | treino | baixo | 01 |
| 11 | [Cabeças separadas de mover e atirar](11_cabecas_mover_atirar.md) | arquitetura | baixo | 01 |
| 12 | [Self-play](12_self_play.md) | treino | médio | 07 |

**O que eu faria primeiro:** 01 a 07. Do 08 em diante são ganhos de teto e de
velocidade.

## Como testar cada mudança

- Uma mudança por vez, com a mesma seed, comparando pela avaliação do item 01.
- Guardar uma recipe por experimento em `recipes/`.
- Critério em degraus: vencer o `idle` → o `random` → o `heuristic` com ruído →
  o `heuristic` normal.

## Sobre os trechos de código

Avaliação, máscara, cabeça fatorada, CNN, buffer por tanque com GAE, uma
iteração de PPO, coleta para imitação, recompensa extra e adversário com ruído
passaram em teste rápido de funcionamento no CPU. Os trechos do self-play não
foram executados. Isso mostra que **rodam**, não que fazem o
modelo aprender.

## Lembrete para a entrega no torneio

O curso pede os arquivos do agente soltos na raiz do zip (`agent.py`, outros
`.py`, `policy.pt`). A pasta `models/` terá que ser juntada em arquivos na raiz
na hora de entregar. A inferência do torneio roda em CPU, com limite de tempo
por ação e pesos de até 50 MB.
