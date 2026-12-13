# EvoRAM-Listings

Redes RAM (weightless) com fiação evoluída por Algoritmo Genético para extrair informação textual de anúncios de e-commerce.

Desenvolvido como parte da disciplina **SSC0713 – Sistemas Evolutivos e Aplicados à Robótica**, oferecida pelo **Instituto de Ciências Matemáticas e de Computação (ICMC), Universidade de São Paulo (USP)**.

## Resumo

Variáveis tabulares de um anúncio (preço, desconto, número de imagens) explicam pouco do seu desempenho de vendas. Este trabalho testa se o texto do anúncio (título e descrição) carrega informação adicional que um modelo evolutivo consiga extrair. O modelo é uma rede RAM, formada por nós que consultam tabelas endereçadas por combinações de palavras. Um Algoritmo Genético decide quais palavras cada nó observa. A rede aprende o resíduo de uma regressão Ridge sobre as variáveis tabulares.

Em 1000 anúncios de 346 lojas, com validação cruzada repetida ($10 \times 5$) separada por loja, o modelo com título e descrição chegou a $R^2 = 0{,}076$ fora da amostra (IC 95% [0,024; 0,127]), contra 0,044 do baseline tabular. O ganho de 0,032 pontos de $R^2$ tem intervalo de confiança que exclui zero (IC 95% [0,003; 0,060]). Uma rede com fiação aleatória, sem evolução, ganha só 0,003, o que indica que a evolução é a fonte do efeito. Com o alvo embaralhado, o modelo não passa de $R^2 = 0$ (o AG piora o modelo em 0,029).

O efeito é pequeno e vem de uma única categoria de produto. Os resultados mostram sinal textual aproveitável, e o modelo ainda não serve como preditor para uso prático.

## Pergunta de pesquisa

Seja $y$ o score de desempenho de um anúncio em $[0, 1]$. A pergunta é se existe uma função do texto, representada por uma rede RAM com fiação evoluída, que reduza o erro quadrático fora da amostra de um modelo que já usa as variáveis tabulares.

* $H_0$: o ganho de $R^2$ da rede RAM sobre o baseline tabular é menor ou igual a zero.
* $H_1$: o ganho é positivo.

O contraste primário é Tab + RAM-GA (título + descrição) contra o baseline tabular. Os demais são secundários e servem para decompor o efeito.

## Dados

Os experimentos usam 1000 anúncios da Shopee Brasil e um score de desempenho em [0, 1] por anúncio. O score é um índice composto de desempenho de vendas, calculado por um procedimento que não faz parte deste repositório. Os resultados valem para esse score e não para vendas medidas diretamente.

| Característica | Valor |
|---|---|
| Anúncios | 1000 |
| Lojas | 346 (194 com um único anúncio, máximo de 57 por loja) |
| Categoria | quase só travesseiros (998 títulos contêm "travesseiro") |
| Score | média 0,30; mediana 0,18; 22,7% acima de 0,5; cauda direita longa |

Os arquivos usados no estudo passaram por `prepare_data.py`: nomes de loja viram identificadores opacos, URLs de imagem e strings de atributos são substituídas por marcadores que preservam só as contagens que o modelo lê, e colunas de ranking, vendas, avaliações, curtidas e datas são removidas. O script verifica que as variáveis tabulares calculadas antes e depois da anonimização são idênticas. Os textos originais pertencem aos vendedores, por isso `data/public/` não é versionado (ver `data/README.md`). O repositório inclui um gerador de dados sintéticos para testar o código.

## Método

### Variáveis tabulares

Oito variáveis: log do preço, desconto, log da razão entre preço máximo e mínimo, número de imagens, número de atributos, presença de marca, comprimento do título e log do comprimento da descrição. Elas alimentam uma regressão Ridge ($\alpha = 25{,}28$) sobre $\sqrt{y}$, padronizadas dentro de cada fold.

### Binarização do texto

Para título e descrição, um vocabulário de unigramas e bigramas é ajustado só no treino do fold, com stopwords em português, `min_df` = $0{,}0698$ e `max_df` = $0{,}85$. Termos com dígitos são descartados. Cada anúncio vira um vetor binário de presença. O vocabulário tem em média 30 termos para o título e 325 para a descrição.

### Rede RAM

Um nó RAM observa $n = 5$ palavras. As 5 presenças binárias formam um endereço $a \in \{0, \ldots, 31\}$ em uma tabela de 32 células. Cada célula guarda uma média encolhida do alvo entre os anúncios de treino que caíram nela:

$$
T[a] = \frac{\sum_i t_i + k\bar{t}}{n_a + k}, \qquad k = 10{,}503
$$

onde $t_i$ é o alvo do estágio (score ou resíduo), $n_a$ é a contagem da célula e $\bar{t}$ a média global. Células raras tendem a $\bar{t}$. A saída da rede é a média das saídas dos nós. O número de nós é limitado por

$$
n_{\mathrm{RAM}} = \min\left(\left\lfloor \frac{V}{2n} \right\rfloor,\; \left\lfloor \frac{N}{8 \cdot 2^n} \right\rfloor\right),
$$

com $V$ o tamanho do vocabulário e $N$ o número de anúncios de treino, o que dá 2 nós por rede neste conjunto de dados.

### Algoritmo Genético

O genoma de uma rede é uma cadeia binária de $n_{\mathrm{RAM}} \times n \times b$ bits, com

$$
b = \left\lceil \log_2 V \right\rceil + 3.
$$

Cada grupo de $b$ bits codifica um inteiro que é mapeado para um índice do vocabulário. Se o índice conflita com uma palavra já escolhida na rede (mesmo token ou um termo contido no outro), o decodificador avança para o próximo índice livre. Isso evita nós com entradas redundantes, como "travesseiro" e "travesseiro ortopédico".

A aptidão de um genoma é calculada sem usar os dados em que a tabela foi aprendida. Para cada um dos 5 folds internos (separados por loja e com purga de clones), as tabelas são aprendidas no treino interno e aplicadas ao fold interno restante, o que produz uma saída out-of-fold $\mathbf{s}$. Com $\mathbf{z}$ a versão padronizada de $\mathbf{s}$ e $\mathbf{r}$ o resíduo a explicar:

$$
w = \max\left(0,\frac{\mathbf{z}^{\mathsf{T}}\mathbf{r}}{N + \alpha_{\mathrm{RAM}}}\right), \qquad
F =
\begin{cases}
\operatorname{MSE}\!\left(\mathbf{r} - (\bar{r} + w\mathbf{z})\right), & w > 0,\\
\operatorname{MSE}(\mathbf{r}) + 0{,}001\left|\frac{\mathbf{z}^{\mathsf{T}}\mathbf{r}}{N}\right|, & w = 0.
\end{cases}
$$

Na segunda condição, a penalidade desencoraja uma associação negativa entre a saída da RAM e o resíduo. O AG minimiza $F$; portanto, uma aptidão menor indica menor erro residual estimado por validação cruzada interna, não necessariamente melhor desempenho fora da amostra externa.

| Parâmetro | Valor |
|---|---|
| População | 80 |
| Gerações | 70 |
| Cruzamento | uniforme, taxa 0,9 |
| Mutação | bit-flip, probabilidade $\mu = 2/L$ por bit, com $L$ bits no genoma |
| Seleção e sobrevivência | padrão do pymoo (torneio, elitismo) |
| Duplicatas | eliminadas |
| Elites | até 8 genomas |

Um hall of fame guarda os 6 melhores genomas de cada geração. Os elites finais saem desse arquivo e da população final em ordem de aptidão, aceitando um candidato só se a similaridade de Jaccard entre seu conjunto de palavras e o de cada elite já aceito for no máximo 0,389 (com relaxamento a 0,7 se faltarem candidatos). A saída da rede é a média das saídas dos elites.

### Cascata sobre o resíduo

As redes são evoluídas em sequência. Seja

$$
r_0 = \sqrt{y} - \widehat{y}_{\mathrm{Ridge,\,OOF}}.
$$

A rede do título evolui sobre $r_0$. A rede da descrição evolui sobre o que sobra depois de descontar o efeito da primeira. Os pesos de cada rede são não negativos e regularizados ($\alpha_{\mathrm{RAM}} = 85{,}73$). A predição final em $\sqrt{y}$ é

$$
\widehat{\sqrt{y}} = \widehat{y}_{\mathrm{Ridge}} + \gamma \left(b_0 + \sum_j w_j z_j\right), \qquad \gamma = 0{,}93.
$$

O resultado é devolvido à escala original elevando ao quadrado e aplicando uma calibração afim com inclinação em $[0, 1]$, ajustada nas predições out-of-fold ($\tau = 0{,}153$).

### Controle com fiação aleatória

Para saber se o ganho vem da evolução ou só de ter uma RAM sobre palavras, o experimento repete a cascata inteira com genomas sorteados ao acaso, sem seleção. Tudo o mais é idêntico: mesmo vocabulário, mesmas tabelas, mesmo número de elites e mesma combinação.

## Protocolo de avaliação

* Validação externa: 10 repetições de 5 folds, com cada loja inteira em um único fold. A atribuição é gulosa e balanceada por tamanho de loja. Semente-base 4242, diferente da usada na otimização de hiperparâmetros.
* Purga de clones: anúncios de treino cujo título, ou cujos primeiros 300 caracteres da descrição, repetem os de algum anúncio de teste são removidos do treino.
* Tudo é ajustado dentro do fold de treino: vocabulário, padronização, AG, tabelas, Ridge e calibração.
* Métricas, sempre fora da amostra: $R^2$ em relação à média do treino (pode ser negativo), correlação de Spearman, MAE e RMSE. As predições de cada repetição são reunidas, as métricas são calculadas por repetição e depois tiradas as médias.
* Incerteza: bootstrap por loja (1000 reamostragens de lojas inteiras com reposição) sobre as predições out-of-fold. O intervalo vai do percentil 2,5 ao 97,5, e $P(\Delta > 0)$ é a fração de reamostragens com diferença positiva. Esse bootstrap não reajusta os modelos, então mede a variabilidade devida à amostra de lojas e deixa de fora a variabilidade do treino. Esta última aparece como desvio-padrão entre repetições em `results.json`.
* Não há correção para comparações múltiplas. Os 4 contrastes devem ser lidos como exploratórios, exceto o primário.
* Verificações: teste placebo com $y$ embaralhado, controle com fiação aleatória e análise de sensibilidade com hiperparâmetros não otimizados.

## Resultados

Experimento principal (`results/main/`), $10 \times 5$ folds, hiperparâmetros da seção de método.

| Modelo | $R^2$ [IC 95%] | Spearman | MAE | RMSE |
|---|---|---|---|---|
| Ridge tabular (baseline) | 0,044 [0,008; 0,078] | 0,197 | 0,2366 | 0,2904 |
| Tab + RAM com fiação aleatória | 0,047 [0,015; 0,077] | 0,204 | 0,2360 | 0,2900 |
| Tab + RAM-GA (título) | 0,062 [0,017; 0,105] | 0,223 | 0,2325 | 0,2876 |
| Tab + RAM-GA (título + descrição) | 0,076 [0,024; 0,127] | 0,260 | 0,2296 | 0,2855 |

Contrastes pareados ($\Delta = A - B$; asterisco quando o IC exclui zero):

| Contraste | $\Delta R^2$ [IC 95%] | $\Delta$Spearman [IC 95%] | $P(\Delta R^2 > 0)$ |
|---|---|---|---|
| RAM-GA (título + descrição) sobre baseline (primário) | +0,032 [+0,003; +0,060] * | +0,063 [+0,015; +0,116] * | 0,99 |
| RAM-GA (título) sobre baseline | +0,018 [+0,002; +0,035] * | +0,026 [−0,007; +0,060] | 0,98 |
| Fiação evoluída sobre fiação aleatória | +0,029 [+0,001; +0,054] * | +0,056 [+0,020; +0,094] * | 0,98 |
| Fiação aleatória sobre baseline | +0,003 [−0,003; +0,009] | +0,007 [−0,008; +0,023] | 0,82 |

Em 9 das 10 repetições o modelo completo superou o baseline em $R^2$. A diferença média entre repetições foi 0,032, com desvio-padrão de 0,016.

### Placebo

Com $y$ embaralhado (`results/placebo/`), o baseline fica em $R^2 = -0{,}0003$ e o modelo completo em $-0{,}029$ [$-0{,}039$; $-0{,}020$]. Sem sinal para encontrar, o AG se ajusta a ruído nos folds internos e prejudica a generalização. O $R^2$ do experimento real, portanto, não vem de vazamento entre treino e teste: o mesmo procedimento aplicado a dados sem relação com o texto produz $R^2$ negativo.

### Sensibilidade aos hiperparâmetros

Os hiperparâmetros do experimento principal foram otimizados antes, nestes mesmos 1000 anúncios, e o $R^2$ do modelo ajustado assim pode ser otimista. A tabela repete o experimento com valores padrão não otimizados (`results/untuned/`: $n = 4$, $k = 25$, `min_df` = $0{,}10$, 5 elites, Jaccard $= 0{,}5$, $\alpha_{\mathrm{tab}} = 25$, $\alpha_{\mathrm{RAM}} = 180$, $\gamma = 0{,}65$, $\tau = 1$).

| Modelo | $R^2$ [IC 95%] | $\Delta R^2$ sobre baseline [IC 95%] |
|---|---|---|
| Ridge tabular (baseline) | 0,041 [0,012; 0,069] | |
| Tab + RAM com fiação aleatória | 0,042 [0,013; 0,068] | +0,001 |
| Tab + RAM-GA (título) | 0,053 [0,019; 0,087] | +0,013 [+0,005; +0,021] |
| Tab + RAM-GA (título + descrição) | 0,063 [0,023; 0,101] | +0,022 [+0,006; +0,037] |

O efeito encolhe de 0,032 para 0,022 e continua com intervalo acima de zero. A diferença entre fiação evoluída e aleatória também se mantém (+0,021 [+0,006; +0,035]). A faixa de 0,02 a 0,03 é uma estimativa razoável do ganho de $R^2$ atribuível ao texto neste conjunto de dados.

### Convergência do AG

<p align="center">
  <img src="results/main/ga_convergence.png" alt="Convergência da melhor aptidão do AG por geração para título e descrição, agregada em 50 folds" width="900">
</p>

**Figura —** Melhor aptidão acumulada por geração para as redes de título e descrição. Cada linha azul-clara corresponde a um dos 50 folds da validação externa (10 repetições × 5 folds); a linha vermelha é a média entre folds. A aptidão é o erro quadrático médio residual estimado por validação cruzada interna, conforme a função objetivo acima; valores menores são preferíveis. O melhor valor acumulado não pode aumentar entre gerações, pois o hall of fame retém os melhores genomas já observados.

Em todos os 50 folds a aptidão final é menor que a inicial. Na média entre folds, a aptidão da rede do título cai de 0,0666 para 0,0648 e a da descrição, de 0,0648 para 0,0612 (MSE do resíduo em $\sqrt{y}$). Como a rede da descrição é otimizada sobre o resíduo deixado pela rede do título, os níveis de aptidão entre os dois painéis não devem ser interpretados como uma comparação direta de desempenho. A figura descreve a otimização interna do AG: não é uma curva de $R^2$ nem uma estimativa direta do desempenho em dados externos.

### Estabilidade da fiação

Uma palavra escolhida em muitos folds, treinados em lojas diferentes e com sementes diferentes, indica fiação estável. A lista abaixo mostra, para os nós líderes, a fração dos 50 folds em que cada palavra apareceu.

Título: kit (80%), fios (74%), confortável (66%), alto (60%), conforto (60%), ortopédico (54%), cervical (42%), toque (42%), antialérgico (40%), travesseiro (40%).

Descrição: corpo (46%), mantendo (40%), composição (36%), design (28%), perfeito (24%), ajuda (24%), tecido poliéster (24%), branco (18%).

A lista mostra quais palavras o AG considera informativas e nada diz sobre o sentido do efeito. A direção aparece nas tabelas dos nós, que estão em `results/main/results.json` para o último fold.

## Discussão

O modelo completo explica 7,6% da variância do score em lojas que não viu no treino, contra 4,4% do baseline. O texto acrescenta 3,2 pontos percentuais, uma alta relativa de cerca de 73% sobre o $R^2$ do baseline. Em termos absolutos o $R^2$ é baixo, o que era esperado: o score depende de tráfego, reputação da loja, preço relativo, logística e sazonalidade, e nada disso está no título ou na descrição.

Três resultados sustentam a leitura de que o AG contribui. A RAM com fiação aleatória não melhora o baseline (+0,003), então a arquitetura sozinha não extrai o sinal. A fiação evoluída supera a aleatória em +0,029. E o placebo mostra que o mesmo pipeline, sem relação real entre texto e score, não produz $R^2$ positivo.

O intervalo do contraste primário tem limite inferior de 0,003, perto de zero, e o bootstrap não considera a variabilidade do treino. A evidência aponta um efeito positivo e pequeno, de magnitude ainda pouco precisa.

## Limitações

* Uma categoria. Quase todos os anúncios são travesseiros. Palavras como "fios" (contagem de fios do tecido) e "ortopédico" são específicas do produto, e nada garante que o resultado se repita em outras categorias.
* Um conjunto de dados e um score. O score é um índice calculado fora deste repositório, e o estudo não o valida contra vendas medidas.
* Seleção de hiperparâmetros nos mesmos dados. A análise de sensibilidade limita o problema, mas um conjunto de teste inédito daria uma estimativa sem esse viés.
* Os resultados são associações. O texto pode estar correlacionado com qualidade do produto, faixa de preço ou perfil da loja, e o estudo não mostra que mudar o título altera o desempenho.
* Redes pequenas. Os tetos amostrais deixam cada rede com 2 nós de 5 entradas, e o vocabulário do título tem cerca de 30 termos depois do filtro de frequência mínima.
* Comparações múltiplas sem correção e bootstrap que não reajusta os modelos, como descrito no protocolo.
* A versão pública é uma simplificação. Seus números não representam o desempenho de nenhum sistema maior do autor.

## Reprodutibilidade

As versões usadas estão em `requirements-lock.txt` (Python 3.12.3). A semente do AG é respeitada, e `tests/test_pipeline.py` verifica que dois ajustes com a mesma semente produzem predições idênticas.

```bash
pip install -r requirements.txt
pytest -q tests

# teste rápido com dados sintéticos
python make_synthetic.py --n 1500 --out data/synthetic
python -m ramga --listings data/synthetic/listings.json --scores data/synthetic/scores.json \
                --repetitions 1 --bootstrap 200

# reproduzir todos os resultados do README (coloque os dados em data/public/)
./run_all.sh
```

O experimento principal leva cerca de 3 minutos para os 50 folds mais o bootstrap em um núcleo, e `run_all.sh` completo leva cerca de 10 minutos. `--set protocol.cache_dir=DIR` grava cada fold em disco e retoma execuções interrompidas. Qualquer hiperparâmetro pode ser alterado com `--set seção.chave=valor`.

## Estrutura do repositório

```
ramga/
  ram.py          vetorização binária, rede RAM, tabelas
  ga.py           AG (pymoo), hall of fame, elites por diversidade, controle aleatório
  combiners.py    Ridge e cascata de sinais RAM
  fold.py         um fold do protocolo
  evaluation.py   validação repetida, métricas, bootstrap por loja
  data.py         leitura, variáveis tabulares, grupos, purga
  target.py       transformação raiz quadrada e calibração
  config.py       hiperparâmetros tipados
  report.py       relatórios e figura
  cli.py          linha de comando
prepare_data.py   anonimização
make_synthetic.py dados sintéticos
run_all.sh        reproduz results/
results/          main, placebo, untuned
tests/
```

## Licença

O código está sob licença MIT (arquivo `LICENSE`). Os textos de anúncios usados no estudo pertencem aos vendedores e não são redistribuídos aqui.

## Como citar

Use o arquivo `CITATION.cff` (o GitHub mostra o botão "Cite this repository").

## Referências

* Aleksander, I., Thomas, W. V., Bowden, P. A. (1984). WISARD: a radical step forward in image recognition. Sensor Review, 4(3), 120-124.
* Aleksander, I., De Gregorio, M., França, F. M. G., Lima, P. M. V., Morton, H. (2009). A brief introduction to weightless neural systems. ESANN 2009.
* Blank, J., Deb, K. (2020). pymoo: multi-objective optimization in Python. IEEE Access, 8, 89497-89509.
* Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. Review of Economics and Statistics, 90(3), 414-427.
* Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics, 7(1), 1-26.
* Hoerl, A. E., Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. Technometrics, 12(1), 55-67.
* Holland, J. H. (1975). Adaptation in Natural and Artificial Systems. University of Michigan Press.
* Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12, 2825-2830.
* Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913-929.
