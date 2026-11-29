# Arquitetura do serviço de IA e regras dos modelos

## 1. Organização do serviço

O serviço é uma aplicação FastAPI independente. Não acessa diretamente o banco de dados, não armazena histórico e não recebe conexão contínua de câmera. O Backend envia os parâmetros por HTTP e recebe os resultados em JSON.

## 2. Visão computacional — YOLOv8n

O caminho de visão está em `vision.py`.

### Entrada

A requisição `AiYoloScanRequest` aceita:

- `video_origem`: caminho/nome de arquivo que precisa estar acessível no servidor;
- `frame_indice`: número do frame a ser lido;
- `pessoas_fila_simuladas`: quantidade opcional para teste sem vídeo;
- `pessoas_estande_simuladas`: quantidade opcional para teste sem vídeo.

### Pipeline identificado

1. O serviço localiza o arquivo com `_localizar_recurso`.
2. Abre o vídeo usando `cv2.VideoCapture`.
3. Posiciona a leitura no índice solicitado.
4. Redimensiona o frame para `640 × 360`.
5. Carrega `yolov8n.pt` pela biblioteca Ultralytics, quando disponível.
6. Executa `track` filtrando a classe `0`.
7. Calcula um ponto inferior central da bounding box (`(centro_x, y2)`).
8. Verifica se esse ponto está dentro do retângulo do balcão ou da fila.
9. Normaliza o ponto para uma escala de `0` a `1000`.

### Regiões definidas no código

| Região | Limites em pixels na imagem 640 × 360 |
|---|---|
| Balcão/estande | `(30, 80, 320, 340)` |
| Fila | `(330, 150, 620, 350)` |

Os limites são constantes do código e precisam ser ajustados para cada enquadramento de câmera. A implementação atual não oferece configuração dinâmica desses polígonos pela requisição.

### Parâmetros de inferência

A chamada atual é `model.track(frame, classes=[0], persist=True, verbose=False)`. Não há definição explícita de `conf`, `iou` ou `imgsz` nessa chamada. O modelo utiliza os padrões da versão instalada da biblioteca Ultralytics.

O campo de confiança recebido no cálculo de indicadores não deve ser confundido com uma avaliação de precisão do detector. Em `inference.py`, `CONFIANCA_TEMPO_REAL` está definido como `0.94` e é utilizado como constante da resposta.

## 3. Condições para executar YOLO real

`motor_visao_disponivel()` verifica a disponibilidade dos módulos `cv2`, `numpy` e `ultralytics`. Contudo, o `requirements.txt` atual não declara esses pacotes. Além disso, o vídeo e os pesos precisam estar acessíveis no ambiente de execução.

Se o arquivo, as dependências ou o processamento não estiverem disponíveis, o serviço utiliza `SIMULACAO_OPTICA_BORDA`. A simulação gera coordenadas artificiais dentro das regiões configuradas e não analisa o conteúdo visual do frame.

## 4. Cálculos de inferência

`inference.py` aplica regras determinísticas a partir da área, quantidade de pessoas, tempo de serviço, número de postos e taxa NFC:

- densidade: pessoas divididas pela área em metros quadrados;
- tempo de espera: baseado na taxa NFC quando informada; caso contrário, utiliza o tempo de serviço multiplicado pela quantidade de pessoas;
- semáforo: verde abaixo de 300 segundos, amarelo até 720 segundos e vermelho acima de 720 segundos;
- anomalias: NFC lento a partir de 45 segundos por pessoa e saturação a partir de 1,5 pessoa por metro quadrado.

O resultado é limitado a 3.600 segundos. Esses valores são constantes definidos no código e devem ser revistos pela equipe se as regras operacionais do projeto forem alteradas.

## 5. Predição de filas

`prediction.py` aplica regressão linear simples aos tempos de espera informados no histórico de cada zona.

- mínimo de amostras: 5;
- limite de espera padrão: 8 minutos;
- horizontes de projeção: 5, 10 e 15 minutos;
- confiança: calculada pelo coeficiente de determinação (`R²`) e pelo número de amostras, com ajuste até 12 amostras;
- níveis de alerta: `COLETANDO`, `ESTOUROU`, `URGENTE`, `AVISO` e `ESTAVEL`.

A função não treina um modelo de Machine Learning. Ela ajusta uma reta aos pontos recebidos na chamada.

## 6. Prompts e ferramentas generativas

Não há prompts textuais no pipeline de inferência YOLO nem chamadas de LLM no código do serviço analisado. Caso a equipe tenha utilizado modelos generativos durante o desenvolvimento, registre as interações no documento de rastreabilidade do Backend, identificando ferramenta, data, prompt original, alterações e validação.
