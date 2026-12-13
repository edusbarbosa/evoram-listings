# EvoRAM-Listings

Redes RAM (redes neurais sem pesos) cuja seleção de entradas é otimizada por Algoritmo Genético para extrair informação textual de anúncios de comércio eletrônico.

Desenvolvido como parte da disciplina **SSC0713 – Sistemas Evolutivos e Aplicados à Robótica**, oferecida pelo **Instituto de Ciências Matemáticas e de Computação (ICMC), Universidade de São Paulo (USP)**.

## Resumo

Variáveis tabulares de um anúncio (preço, desconto e número de imagens) explicam pouco da pontuação de desempenho. Este trabalho investiga se o título e a descrição contêm informação adicional que um modelo evolutivo consiga extrair. O modelo é uma rede RAM formada por nós que consultam tabelas endereçadas por combinações de palavras. Um Algoritmo Genético seleciona as palavras observadas por cada nó. A rede aprende o resíduo de uma regressão Ridge baseada nas variáveis tabulares.

Em 1000 anúncios de 346 lojas, avaliados por validação cruzada repetida ($10 \times 5$) com separação por loja, o modelo que usa título e descrição obteve $R^2 = 0{,}076$ fora da amostra (IC de 95% [0,024; 0,127]), ante 0,044 do modelo de referência tabular. O ganho de 0,032 em $R^2$ tem intervalo de confiança que exclui zero (IC de 95% [0,003; 0,060]). Uma rede com seleção aleatória de entradas, sem evolução, melhora o resultado em apenas 0,003, o que sugere que o ganho vem da otimização pelo AG. Com o alvo embaralhado, o modelo não supera $R^2 = 0$; na verdade, o AG reduz o resultado em 0,029.

O efeito é pequeno e vem de uma única categoria de produto. Os resultados indicam que o texto contém algum sinal preditivo, mas o desempenho do modelo ainda é insuficiente para uso prático.

## Pergunta de pesquisa

Seja $y$ o score de desempenho de um anúncio em $[0, 1]$. A pergunta é se existe uma função do texto, representada por uma rede RAM com entradas selecionadas por um AG, que reduza o erro quadrático fora da amostra de um modelo que já usa as variáveis tabulares.

* $H_0$: o ganho de $R^2$ da rede RAM sobre o modelo de referência tabular é menor ou igual a zero.
* $H_1$: o ganho é positivo.

O contraste primário compara o modelo tabular acrescido da RAM-GA (título + descrição) com o modelo de referência tabular. Os demais contrastes são secundários e ajudam a decompor o efeito.

## Dados

Os experimentos usam 1000 anúncios da Shopee Brasil e um score de desempenho em [0, 1] por anúncio. O score é um índice composto de desempenho de vendas, calculado por um procedimento que não faz parte deste repositório. Os resultados se referem a esse índice, não a vendas medidas diretamente.

| Característica | Valor |
|:---|---:|
| Anúncios | 1000 |
| Lojas | 346 (194 com um único anúncio; máximo de 57 por loja) |
| Categoria | Quase exclusivamente travesseiros (998 títulos contêm "travesseiro") |
| score | média 0,30; mediana 0,18; 22,7% acima de 0,5; distribuição assimétrica à direita |

Os arquivos usados no estudo passaram por `prepare_data.py`: nomes de loja viram identificadores opacos, URLs de imagem e strings de atributos são substituídas por marcadores que preservam só as contagens que o modelo lê, e colunas de ranking, vendas, avaliações, curtidas e datas são removidas. O script verifica que as variáveis tabulares calculadas antes e depois da anonimização são idênticas. Os textos originais pertencem aos vendedores, por isso `data/public/` não é versionado (ver `data/README.md`). O repositório inclui um gerador de dados sintéticos para testar o código.

## Método

### Variáveis tabulares

As oito variáveis são: log do preço, desconto, log da razão entre preço máximo e mínimo, número de imagens, número de atributos, presença de marca, comprimento do título e log do comprimento da descrição. Padronizadas em cada partição, elas são usadas por uma regressão Ridge ($\alpha = 25{,}28$) para prever $\sqrt{y}$.

### Binarização do texto

Para título e descrição, o vocabulário de unigramas e bigramas é ajustado apenas na partição de treino, com remoção de palavras funcionais em português, `min_df` = $0{,}0698$ e `max_df` = $0{,}85$. Termos que contêm dígitos são descartados. Cada anúncio é representado por um vetor binário de presença. O vocabulário tem, em média, 30 termos para o título e 325 para a descrição.

### Rede RAM

Cada nó RAM observa $n = 5$ palavras. As cinco presenças binárias formam um endereço $a \in \{0, \ldots, 31\}$ em uma tabela de 32 células. Cada célula armazena a média do alvo, suavizada em direção à média global:

$$
T[a] = \frac{\sum_{i:\,a_i=a} t_i + k\bar{t}}{n_a + k}, \qquad k = 10{,}503
$$

onde $t_i$ é o alvo do estágio (score ou resíduo), $n_a$ é o número de anúncios na célula e $\bar{t}$ é a média global do alvo. Células com poucos anúncios têm estimativas mais próximas de $\bar{t}$. A saída da rede é a média das saídas dos nós. O número de nós é limitado por

$$
n_{\mathrm{RAM}} = \max\left(1,\; \min\left(\left\lfloor \frac{V}{2n} \right\rfloor,\; \left\lfloor \frac{N}{8 \cdot 2^n} \right\rfloor\right)\right),
$$

com $V$ o tamanho do vocabulário e $N$ o número de anúncios de treino, o que dá 2 nós por rede neste conjunto de dados.

### Algoritmo Genético

O genoma de uma rede é uma cadeia binária de $n_{\mathrm{RAM}} \times n \times b$ bits, com

$$
b = \left\lceil \log_2 V \right\rceil + 3.
$$

Cada grupo de $b$ bits codifica um inteiro que é mapeado para um índice do vocabulário. Se o índice conflita com uma palavra já escolhida na rede (mesmo token ou um termo contido no outro), o decodificador avança para o próximo índice livre. Isso evita nós com entradas redundantes, como "travesseiro" e "travesseiro ortopédico".

A aptidão de um genoma é calculada sem avaliar a tabela nos mesmos anúncios usados para aprendê-la. Em cada uma das 5 partições internas, separadas por loja e com remoção de anúncios duplicados, as tabelas são aprendidas no subconjunto de treino e aplicadas ao subconjunto reservado. Isso produz predições fora da amostra interna, reunidas no vetor $\mathbf{s}$. Seja $\mathbf{z}$ a versão padronizada de $\mathbf{s}$ e $\mathbf{r}$ o resíduo a explicar:

$$
\begin{aligned}
w &= \max\left(0,\frac{\mathbf{z}^{\mathsf{T}}\mathbf{r}}{N + \alpha_{\mathrm{RAM}}}\right),\\
F &=
\begin{cases}
\mathrm{EQM}\!\left(\mathbf{r} - (\bar{r} + w\mathbf{z})\right), & w > 0,\\
\mathrm{EQM}(\mathbf{r}) + 0{,}001\left|\frac{\mathbf{z}^{\mathsf{T}}\mathbf{r}}{N}\right|, & w = 0.
\end{cases}
\end{aligned}
$$

Aqui, $\mathrm{EQM}$ denota o erro quadrático médio, $N$ é o número de anúncios de treino, $\bar{r}$ é a média do resíduo e $\alpha_{\mathrm{RAM}}$ controla a regularização do peso. Se $\mathbf{s}$ for constante, a implementação atribui $F = \mathrm{EQM}(\mathbf{r}) + 1$. Quando $w = 0$, a penalidade desencoraja uma associação não positiva de grande magnitude entre a saída da RAM e o resíduo. O AG minimiza $F$; uma aptidão menor indica menor erro residual estimado pela validação cruzada interna, mas não garante melhor desempenho na avaliação externa.

| Parâmetro | Valor |
|:---|---:|
| População | 80 |
| Gerações | 70 |
| Cruzamento | uniforme; taxa 0,9 |
| Mutação | inversão de bit; probabilidade $\mu = 2/L$, em que $L$ é o tamanho do genoma em bits |
| Seleção e sobrevivência | padrão do pymoo (torneio e elitismo) |
| Genomas duplicados | eliminados |
| Indivíduos de elite | até 8 genomas |

Um arquivo histórico guarda os 6 melhores genomas de cada geração. Os indivíduos de elite são selecionados desse arquivo e da população final, em ordem de aptidão. Um candidato é aceito se a similaridade de Jaccard entre seu conjunto de palavras e o de cada indivíduo já selecionado for, no máximo, 0,389; se não houver candidatos suficientes, o limite é relaxado para 0,7. A saída da rede é a média das saídas dos indivíduos selecionados.

### Cascata sobre o resíduo

As redes são evoluídas em sequência. Seja

$$
r_0 = u - \widehat{u}_{\mathrm{Ridge,\,CV}}.
$$

em que $u = \sqrt{y}$. A rede do título é otimizada para explicar $r_0$. A rede da descrição é otimizada para explicar o resíduo que resta após considerar a primeira rede. Os pesos das redes são não negativos e regularizados ($\alpha_{\mathrm{RAM}} = 85{,}73$). A predição final na escala transformada é

$$
\hat{u} = \widehat{u}_{\mathrm{Ridge}} + \gamma \left(b_0 + \sum_j w_j z_j\right), \qquad \gamma = 0{,}93.
$$

Em seguida, a predição é convertida de volta para a escala original, elevando-a ao quadrado, e recebe uma calibração afim com inclinação em $[0, 1]$, ajustada nas predições fora da amostra interna ($\tau = 0{,}153$).

### Controle com seleção aleatória de entradas

Para avaliar se o ganho vem da evolução ou apenas do uso de uma RAM aplicada ao texto, o experimento repete toda a cascata com genomas aleatórios, sem seleção evolutiva. Os demais elementos permanecem iguais: vocabulário, tabelas, número de indivíduos e forma de agregação.

## Protocolo de avaliação

* Validação externa: 10 repetições de validação cruzada com 5 partições; todos os anúncios de uma loja ficam na mesma partição. Um algoritmo guloso distribui as lojas entre as partições, buscando balanceá-las pelo número de anúncios. A semente principal é 4242, diferente da usada na otimização de hiperparâmetros.
* Remoção de duplicatas: anúncios de treino cujo título, ou cujos primeiros 300 caracteres da descrição, coincidem com os de algum anúncio de teste são excluídos do treino.
* Todos os componentes são ajustados apenas com os dados de treino de cada partição: vocabulário, padronização, AG, tabelas RAM, Ridge e calibração.
* Métricas fora da amostra: $R^2$ em relação à média do treino (pode ser negativo), correlação de Spearman, MAE e RMSE. As métricas são calculadas separadamente em cada repetição e, em seguida, suas médias são apresentadas.
* Incerteza: bootstrap por loja, com 1000 reamostragens de lojas inteiras com reposição, aplicado às predições fora da amostra. O intervalo vai do percentil 2,5 ao 97,5, e $P(\Delta > 0)$ é a proporção de reamostragens com diferença positiva. Como o bootstrap não reajusta os modelos, ele mede a variabilidade associada à amostra de lojas, mas não a variabilidade do treinamento. Esta última é resumida pelo desvio-padrão entre repetições em `results.json`.
* Não há correção para comparações múltiplas. Os 4 contrastes devem ser lidos como exploratórios, exceto o primário.
* Verificações: teste placebo com $y$ embaralhado, controle com seleção aleatória de entradas e análise de sensibilidade com hiperparâmetros não otimizados.

## Resultados

Experimento principal (`results/main/`), $10 \times 5$ partições, com os hiperparâmetros descritos na seção de método.

| Modelo | $R^2$ [IC 95%] | Spearman | MAE | RMSE |
|:---|---:|---:|---:|---:|
| Ridge tabular (referência) | 0,044 [0,008; 0,078] | 0,197 | 0,2366 | 0,2904 |
| Tab + RAM com seleção aleatória | 0,047 [0,015; 0,077] | 0,204 | 0,2360 | 0,2900 |
| Tab + RAM-GA (título) | 0,062 [0,017; 0,105] | 0,223 | 0,2325 | 0,2876 |
| Tab + RAM-GA (título + descrição) | 0,076 [0,024; 0,127] | 0,260 | 0,2296 | 0,2855 |

Contrastes pareados ($\Delta = A - B$; asterisco quando o IC exclui zero):

| Contraste | $\Delta R^2$ [IC 95%] | $\Delta\,\mathrm{Spearman}$ [IC 95%] | $P(\Delta R^2 > 0)$ |
|:---|---:|---:|---:|
| RAM-GA (título + descrição) vs. referência (primário) | +0,032 [+0,003; +0,060] * | +0,063 [+0,015; +0,116] * | 0,99 |
| RAM-GA (título) vs. referência | +0,018 [+0,002; +0,035] * | +0,026 [−0,007; +0,060] | 0,98 |
| Seleção evolutiva vs. aleatória | +0,029 [+0,001; +0,054] * | +0,056 [+0,020; +0,094] * | 0,98 |
| Seleção aleatória vs. referência | +0,003 [−0,003; +0,009] | +0,007 [−0,008; +0,023] | 0,82 |

Em 9 das 10 repetições, o modelo completo superou o modelo de referência em $R^2$. A diferença média entre repetições foi 0,032, com desvio-padrão de 0,016.

### Placebo

Com $y$ embaralhado (`results/placebo/`), o modelo de referência obtém $R^2 = -0{,}0003$ e o modelo completo, $-0{,}029$ [$-0{,}039$; $-0{,}020$]. Sem sinal real a identificar, o AG se ajusta ao ruído das partições internas e prejudica a generalização. Assim, o $R^2$ positivo do experimento principal não é reproduzido quando texto e alvo deixam de ter relação.

### Sensibilidade aos hiperparâmetros

Os hiperparâmetros do experimento principal foram otimizados previamente usando os mesmos 1000 anúncios, o que pode tornar otimista o $R^2$ do modelo ajustado. A tabela apresenta também uma análise com valores padrão, não otimizados (`results/untuned/`: $n = 4$, $k = 25$, `min_df` = $0{,}10$, 5 indivíduos, Jaccard $= 0{,}5$, $\alpha_{\mathrm{tab}} = 25$, $\alpha_{\mathrm{RAM}} = 180$, $\gamma = 0{,}65$, $\tau = 1$).

| Modelo | $R^2$ [IC 95%] | $\Delta R^2$ sobre a referência [IC 95%] |
|:---|---:|---:|
| Ridge tabular (referência) | 0,041 [0,012; 0,069] | — |
| Tab + RAM com seleção aleatória | 0,042 [0,013; 0,068] | +0,001 |
| Tab + RAM-GA (título) | 0,053 [0,019; 0,087] | +0,013 [+0,005; +0,021] |
| Tab + RAM-GA (título + descrição) | 0,063 [0,023; 0,101] | +0,022 [+0,006; +0,037] |

O efeito diminui de 0,032 para 0,022 e o intervalo continua acima de zero. A diferença entre seleção evolutiva e aleatória também se mantém (+0,021 [+0,006; +0,035]). A faixa de 0,02 a 0,03 é uma estimativa razoável do ganho de $R^2$ associado ao texto neste conjunto de dados.

### Convergência do AG

<p align="center">
  <img src="results/main/ga_convergence.png" alt="Convergência da melhor aptidão do AG por geração para título e descrição, agregada em 50 partições" width="900">
</p>

**Figura —** Melhor aptidão acumulada por geração para as redes de título e descrição. Cada linha azul-clara representa uma das 50 partições da validação externa (10 repetições × 5 partições); a linha vermelha mostra a média entre partições. A aptidão é o erro quadrático médio (EQM) do resíduo, estimado por validação cruzada interna; valores menores são preferíveis. O melhor valor acumulado não pode aumentar entre gerações porque o algoritmo conserva os melhores genomas já encontrados.

Em todas as 50 partições, a aptidão final é menor que a inicial. Na média, a aptidão da rede de título cai de 0,0666 para 0,0648 e a da rede de descrição, de 0,0648 para 0,0612 (EQM do resíduo na escala $\sqrt{y}$). A rede de descrição é otimizada sobre o resíduo deixado pela rede de título; portanto, os valores dos dois painéis não devem ser comparados diretamente. A figura mostra a otimização interna do AG: não representa uma curva de $R^2$ nem estima diretamente o desempenho em dados externos.

### Estabilidade na seleção das entradas

Uma palavra selecionada repetidamente em partições com lojas e sementes diferentes indica estabilidade na escolha das entradas. A lista abaixo mostra, para os nós líderes, a proporção das 50 partições em que cada palavra apareceu.

Título: kit (80%), fios (74%), confortável (66%), alto (60%), conforto (60%), ortopédico (54%), cervical (42%), toque (42%), antialérgico (40%), travesseiro (40%).

Descrição: corpo (46%), mantendo (40%), composição (36%), design (28%), perfeito (24%), ajuda (24%), tecido poliéster (24%), branco (18%).

A lista mostra quais palavras o AG considera informativas, mas não indica o sentido do efeito. A direção aparece nas tabelas dos nós, disponíveis em `results/main/results.json` para a última partição.

## Discussão

O modelo completo explica 7,6% da variância do score em lojas não observadas no treino, ante 4,4% do modelo de referência. O texto acrescenta 3,2 pontos percentuais, um aumento relativo de cerca de 73% no $R^2$ da referência. Em termos absolutos, o $R^2$ continua baixo, como esperado: o score também depende de tráfego, reputação da loja, preço relativo, logística e sazonalidade, fatores que não aparecem no título nem na descrição.

Três resultados indicam contribuição do AG. A RAM com seleção aleatória não melhora a referência (+0,003), portanto a arquitetura, por si só, não parece extrair o sinal. A seleção evolutiva supera a aleatória em +0,029. Além disso, no teste placebo, o mesmo procedimento não produz $R^2$ positivo quando texto e score não têm relação.

O intervalo do contraste primário tem limite inferior de 0,003, perto de zero, e o bootstrap não considera a variabilidade do treino. A evidência aponta um efeito positivo e pequeno, de magnitude ainda pouco precisa.

## Limitações

* Uma categoria. Quase todos os anúncios são travesseiros. Palavras como "fios" (contagem de fios do tecido) e "ortopédico" são específicas do produto, e nada garante que o resultado se repita em outras categorias.
* Um conjunto de dados e um score. O índice foi calculado fora deste repositório e não foi validado neste estudo contra vendas medidas diretamente.
* Seleção de hiperparâmetros nos mesmos dados. A análise de sensibilidade limita o problema, mas um conjunto de teste inédito daria uma estimativa sem esse viés.
* Os resultados são associações. O texto pode estar correlacionado com qualidade do produto, faixa de preço ou perfil da loja, e o estudo não mostra que mudar o título altera o desempenho.
* Redes pequenas. Os tetos amostrais deixam cada rede com 2 nós de 5 entradas, e o vocabulário do título tem cerca de 30 termos depois do filtro de frequência mínima.
* Comparações múltiplas sem correção e bootstrap que não reajusta os modelos, como descrito no protocolo.
* A versão pública é uma simplificação. Seus números não representam o desempenho de nenhum sistema maior do autor.

## Reprodutibilidade

As versões usadas estão em `requirements-lock.txt` (Python 3.12.3). A semente do AG é respeitada, e o teste de integração `tests/test_pipeline.py` verifica que dois ajustes com a mesma semente produzem predições idênticas.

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

O experimento principal leva cerca de 3 minutos para as 50 partições e o bootstrap em um núcleo; a execução completa de `run_all.sh` leva cerca de 10 minutos. `--set protocol.cache_dir=DIR` salva cada partição em disco e permite retomar uma execução interrompida. Qualquer hiperparâmetro pode ser alterado com `--set seção.chave=valor`.

## Estrutura do repositório

```
ramga/
  ram.py          vetorização binária, rede RAM, tabelas
  ga.py           AG (pymoo), arquivo histórico, seleção por diversidade e controle aleatório
  combiners.py    Ridge e cascata de sinais RAM
  fold.py         processamento de uma partição do protocolo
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
