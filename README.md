# Venue Intelligence — Serviço de IA

Microsserviço independente desenvolvido com FastAPI. Recebe dados do Backend, executa cálculos de inferência, tenta processar frames de vídeo com YOLOv8n e calcula projeções de tempo de espera por regressão linear.

## Repositórios relacionados

- **Serviço de IA:** https://github.com/JonasGsilva1/venue-inteligence-ia
- **Backend:** https://github.com/JonasGsilva1/api-venue
- **Frontend:** https://github.com/luizaaraujo22022-lab/venue-intelligence-ui

## Responsabilidades do serviço

- calcular tempo de espera, densidade, semáforo e anomalias;
- analisar um frame de um vídeo que esteja acessível no sistema de arquivos do servidor;
- detectar a classe pessoa com YOLOv8n, quando as dependências e os arquivos necessários estão disponíveis;
- separar as detecções entre as regiões de fila e balcão/estande definidas no código;
- retornar uma simulação de coordenadas quando a inferência real não pode ser executada;
- calcular projeções de espera para 5, 10 e 15 minutos por regressão linear.

O serviço é stateless: não possui conexão com o banco de dados do Backend e não mantém o histórico das zonas. Os dados e amostras são recebidos em cada requisição.

## Tecnologias

- Python
- FastAPI
- Uvicorn
- Pydantic
- Ultralytics YOLOv8n, OpenCV e NumPy no caminho opcional de visão computacional

## Estrutura

```text
.
├── main.py             # Rotas FastAPI
├── config.py           # Leitura das variáveis de ambiente
├── contracts.py        # Contratos Pydantic
├── vision.py           # YOLOv8n e simulação de coordenadas
├── inference.py        # Cálculo de espera, densidade e anomalias
├── prediction.py       # Regressão linear de filas
├── requirements.txt    # Dependências básicas do serviço
├── requirements-dev.txt
├── render.yaml         # Configuração de implantação no Render
└── tests/
```

## Requisitos e instalação

- Python instalado;
- pip;
- para inferência YOLO real: OpenCV, NumPy e Ultralytics instalados e disponíveis no ambiente;
- arquivo de vídeo acessível ao processo da aplicação.

### 1. Clonar e criar ambiente

```bash
git clone https://github.com/JonasGsilva1/venue-inteligence-ia.git
cd venue-inteligence-ia
python -m venv .venv
```

Ativar no Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Ativar no Linux/macOS:

```bash
source .venv/bin/activate
```

### 2. Instalar dependências básicas

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Dependências opcionais para YOLO real

**Atenção:** o `requirements.txt` enviado no repositório contém FastAPI, Uvicorn e Pydantic. Ele não instala atualmente `opencv`, `numpy` nem `ultralytics`. O código tenta importar essas bibliotecas em tempo de execução e usa a simulação quando elas não estão disponíveis.

Para testar localmente o caminho de visão computacional, instale as dependências necessárias:

```bash
pip install opencv-python-headless numpy ultralytics
```

Antes de fazer deploy, a equipe deve registrar versões compatíveis dessas bibliotecas no arquivo de dependências do projeto e validar o build no ambiente de destino. O deploy Render descrito em `render.yaml` executa apenas `pip install -r requirements.txt`; portanto, com o arquivo atual, as dependências de YOLO não são instaladas automaticamente.

O arquivo `yolov8n.pt` não está incluído no ZIP analisado. O código procura esse arquivo localmente e, se não o encontrar, instancia o modelo pelo nome `yolov8n.pt`. Garanta que os pesos possam ser obtidos e carregados no ambiente de execução.

### 4. Configurar variáveis

O arquivo `.env.example` lista as variáveis utilizadas. A implementação atual de `config.py` lê diretamente `os.getenv` e não carrega `.env` automaticamente. Portanto, configure as variáveis no terminal, na IDE ou no painel do provedor de hospedagem.

| Variável | Uso |
|---|---|
| `PORT` | Porta informada pelo provedor de hospedagem; localmente, o exemplo usa 8001. |
| `AI_ENGINE_SECRET` | Segredo compartilhado com o Backend. Quando preenchido, as rotas protegidas exigem `X-AI-Secret`. |
| `AI_ENGINE_TIMEOUT_SEG` | Tempo configurado para a inferência assíncrona. Padrão no código: 2,5 segundos. |
| `CORS_ORIGINS` | Origens permitidas pelo CORS. |
| `PYTHONUNBUFFERED` | Configuração de saída de logs sem buffer. |

Se `AI_ENGINE_SECRET` estiver vazio, a verificação do cabeçalho não bloqueia as rotas. Em ambiente integrado, configure o mesmo valor no Backend (`AI_ENGINE_SECRET`) e neste serviço.

### 5. Iniciar localmente

Execute na raiz do repositório:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

A documentação ficará em:

- Swagger: http://localhost:8001/docs
- ReDoc: http://localhost:8001/redoc
- Saúde: http://localhost:8001/ai/v1/health

## Endpoints

| Método | Rota | Função |
|---|---|---|
| `GET` | `/ai/v1/health` | Verifica o serviço e informa se as bibliotecas de visão podem ser importadas. |
| `POST` | `/ai/v1/inferencia` | Calcula espera, densidade, semáforo e anomalias. |
| `POST` | `/ai/v1/yolo-scan` | Tenta analisar um frame local com YOLO ou retorna simulação. |
| `POST` | `/ai/v1/predicoes/calcular` | Calcula projeções de espera a partir de amostras recebidas. |

As rotas POST exigem `X-AI-Secret` quando `AI_ENGINE_SECRET` está configurada. Os contratos completos estão em `contracts.py` e no Swagger.

## Como funciona o processamento YOLO

A rota `/ai/v1/yolo-scan` recebe `video_origem` e `frame_indice`. `vision.py` procura o vídeo no sistema de arquivos do serviço, abre o frame com OpenCV, redimensiona para `640 × 360` e chama o modelo com `classes=[0]` e `persist=True`. A posição inferior central de cada caixa detectada é comparada com as áreas retangulares de balcão e fila. As coordenadas são normalizadas para `0..1000`.

O código não define explicitamente os limiares `conf` e `iou`. Não os informe na documentação como valores personalizados sem antes adicioná-los à chamada do modelo e validá-los.

## Diferença entre inferência real e simulação

A resposta informa `motor_visao`:

- `YOLOv8n_REAL`: o código conseguiu abrir o vídeo/frame e executar a chamada do modelo;
- `SIMULACAO_OPTICA_BORDA`: o processamento real não foi concluído ou foram fornecidas quantidades simuladas; as coordenadas retornadas são artificiais.

A rota de saúde informa se as bibliotecas podem ser importadas. Isso não garante, por si só, que os pesos e o arquivo de vídeo estejam disponíveis.

**O Google Drive não é conectado automaticamente à inferência neste serviço.** A rota recebe um caminho de arquivo local. A listagem e a reprodução dos vídeos no Drive são implementadas no Backend; para analisar um vídeo do Drive, é necessário disponibilizá-lo também no sistema de arquivos do serviço de IA ou implementar uma transferência/streaming.

## Predição de filas

`prediction.py` utiliza regressão linear sobre as amostras de tempo de espera recebidas na requisição. O cálculo exige pelo menos cinco amostras. A resposta contém projeções para 5, 10 e 15 minutos, estimativa de tempo até o limite, confiança calculada a partir do ajuste da reta e nível de alerta.

Esse cálculo é estatístico e não corresponde a um modelo de aprendizado treinado com uma base externa.

## Testes

Instale as dependências de desenvolvimento e execute:

```bash
pip install -r requirements-dev.txt
pytest -v
```

Os testes disponíveis cobrem saúde, autenticação por segredo, contratos, cálculo de inferência, varredura simulada e regressão linear. Eles não comprovam a precisão do YOLO em gravações reais.
