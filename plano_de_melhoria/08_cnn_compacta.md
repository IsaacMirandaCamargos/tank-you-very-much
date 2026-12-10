# 08. CNN compacta

**Tipo:** arquitetura · **Esforço:** médio · **Depende de:** nada (testar com 01 a 04)

## Problema do MLP atual

- A grade é achatada: o que a rede aprende sobre "inimigo à direita" não serve
  para a casa vizinha. Cada posição é aprendida do zero.
- 2.574.969 parâmetros, 96,6% na primeira camada.
- A janela é quase vazia: formas em 2,8% das casas, tanques em 0,7%, invasores em
  0,03%. Mesmo assim, cada casa vazia entra como um vetor aleatório do embedding.

## Mudança

Mantém a separação em categórico / float / escalar e os embeddings que já existem.

1. "Casa vazia" vira vetor **zero** (só nos canais espaciais; no dono da torre,
   0 significa "neutra" e tem que continuar existindo).
2. Convoluções reaproveitam o mesmo filtro em todas as posições.
3. Escalares entram depois das convoluções, sem replicar nas 225 casas.

```python
class CNNPolicyNet(nn.Module):
    def __init__(self, n_actions=81, emb_dim=4, scalar_emb_dim=4, hidden=256):
        super().__init__()
        self.cat_emb = CategoricalEmbedding(CAT_SPEC, emb_dim)
        self.sca_cat_emb = CategoricalEmbedding(SCALAR_CAT_SPEC, scalar_emb_dim)
        c_in = len(CATEGORICAL_CH) * emb_dim + len(FLOAT_CH)          # 43
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, 32, 3, padding=1), nn.ReLU(),             # 15x15
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),     #  8x8
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU())     #  4x4
        feat = 64 * 4 * 4 + 6 * scalar_emb_dim + 19                   # 1067
        self.trunk = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.pi.weight *= 0.01
            self.pi.bias.zero_()

    def features(self, obs):
        cat, flt, sca_cat, sca_flt = split_obs(obs)
        emb = self.cat_emb(cat) * (cat != 0).unsqueeze(-1)    # vazio = zero
        emb = emb.permute(0, 1, 4, 2, 3).flatten(1, 2)        # (B,36,15,15)
        grid = self.conv(torch.cat([emb, flt], dim=1)).flatten(1)
        sca = self.sca_cat_emb(sca_cat).flatten(1)
        return self.trunk(torch.cat([grid, sca, sca_flt], dim=1))

    def forward(self, obs):
        return self.pi(self.features(obs))

    def policy_value(self, obs):
        h = self.features(obs)
        return self.pi(h), self.v(h).squeeze(-1)
```

A saída é achatada em vez de usar média global, porque **onde** as coisas estão em
relação ao tanque importa.

## Comparação

| | MLP atual | CNN proposta |
| --- | --- | --- |
| Parâmetros | 2.574.969 | 362.618 |
| Forward em CPU, 1 observação | 0,16 ms | 0,20 a 0,23 ms |

Tempos medidos com a máquina ocupada por outro treino; servem de ordem de
grandeza.

## Na recipe (`recipes/cnn.yaml`)

```yaml
model:
  name: CNNPolicyNet
  hidden: 256
  emb_dim: 4
  scalar_emb_dim: 4
```

Registrar a classe em `models/__init__.py`.

## Como validar

Mesmo treino e mesmas seeds, MLP contra CNN, comparando a avaliação por número de
decisões coletadas. A melhora é esperada, mas ainda não foi medida.

## Variação a testar depois

Os canais binários já são 0/1: poderiam entrar direto como float, deixando
embedding só para forma e classe (e compartilhando a tabela de classe entre
aliado e inimigo).
