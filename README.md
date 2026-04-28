# Reconhecimento Facial com Qdrant

Sistema de reconhecimento facial baseado em busca por **similaridade de cosseno** em embeddings vetoriais. Utiliza DeepFace para extração de características faciais e Qdrant como banco de dados vetorial.

---

## Sumário

- [Como funciona](#como-funciona)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Pré-requisitos](#pré-requisitos)
- [Como rodar](#como-rodar)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Descrição de cada arquivo](#descrição-de-cada-arquivo)
- [Como usar a interface](#como-usar-a-interface)
- [Conceitos importantes](#conceitos-importantes)

---

## Como funciona

O sistema converte rostos em vetores numéricos (embeddings) e os armazena em um banco de dados especializado em busca vetorial. Ao reconhecer uma pessoa, o rosto da foto de consulta é convertido no mesmo tipo de vetor e o sistema busca os vetores mais similares já cadastrados.

```
Foto enviada
    ↓
Detector de rosto (RetinaFace)   ← localiza o rosto na imagem
    ↓
Modelo FaceNet512                ← converte o rosto em 512 números
    ↓
Normalização L2                  ← prepara para similaridade de cosseno
    ↓
Vetor de 512 dimensões
    ↓
Qdrant (banco vetorial)          ← armazena ou busca por similaridade
```

---

## Tecnologias utilizadas

| Tecnologia | Função |
|---|---|
| **Streamlit** | Interface web da aplicação |
| **DeepFace** | Detecção e extração de embeddings faciais |
| **FaceNet512** | Modelo de reconhecimento facial (512 dimensões) |
| **RetinaFace** | Detector de rostos nas imagens |
| **Qdrant** | Banco de dados vetorial (busca por similaridade) |
| **Docker** | Executa o Qdrant em container isolado |

---

## Pré-requisitos

- [Python 3.10+](https://www.python.org/downloads/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado e em execução
- pip (gerenciador de pacotes Python)

---

## Como rodar

### 1. Clone o repositório

```bash
git clone <url-do-repositorio>
cd reconhecimento-facial-qdrant
```

### 2. Crie e ative um ambiente virtual Python

```bash
python -m venv .venv
```

**No Mac/Linux:**
```bash
source .venv/bin/activate
```

**No Windows:**
```bash
.venv\Scripts\activate
```

### 3. Instale as dependências Python

```bash
pip install streamlit deepface qdrant-client numpy Pillow tf-keras
```

> Na primeira execução, o DeepFace baixará automaticamente os pesos dos modelos FaceNet512 e RetinaFace. Isso pode levar alguns minutos dependendo da sua conexão.

### 4. Suba o Qdrant com Docker

```bash
docker compose up -d
```

Isso inicia o container do Qdrant em segundo plano. Para verificar se está rodando:

```bash
docker ps
```

Você deve ver o container `qdrant_face_recognition` com status `Up`.

### 5. Inicie a aplicação

```bash
streamlit run app.py
```

A aplicação abrirá automaticamente no seu navegador em `http://localhost:8501`.

---

### Parar a aplicação

Para parar o Streamlit: pressione `Ctrl+C` no terminal.

Para parar o Qdrant:

```bash
docker compose down
```

> Os dados cadastrados ficam salvos na pasta `qdrant_storage/` e persistem entre reinicializações.

---

## Estrutura do projeto

```
reconhecimento-facial-qdrant/
│
├── app.py                  # Interface web (Streamlit)
│
├── src/
│   ├── embeddings.py       # Geração de embeddings com DeepFace
│   └── qdrant_manager.py   # Comunicação com o Qdrant
│
├── docker-compose.yml      # Configuração do container Qdrant
│
└── qdrant_storage/         # Dados persistidos do Qdrant (gerado automaticamente)
```

---

## Descrição de cada arquivo

### `app.py` — Interface da aplicação

Ponto de entrada do sistema. Cria a interface web com três abas:

- **Cadastrar**: recebe nome e foto, gera o embedding e salva no Qdrant
- **Reconhecer**: recebe uma foto, gera o embedding e busca os rostos mais similares
- **Listar**: exibe todas as pessoas cadastradas

Também oferece na barra lateral:
- Slider para ajustar o **limiar de similaridade** (threshold) entre 0.0 e 1.0
- Contador de rostos cadastrados
- Botão para limpar toda a base de dados

---

### `src/embeddings.py` — Geração de embeddings

Responsável por transformar uma imagem de rosto em um vetor numérico.

**Função `generate_embedding(image_path)`**
- Recebe o caminho de uma imagem
- Usa o **RetinaFace** para detectar e localizar o rosto
- Usa o **FaceNet512** para gerar um vetor de 512 números representando as características únicas daquele rosto
- Normaliza o vetor (divide pela sua norma) para habilitar a similaridade de cosseno
- Retorna o vetor como `numpy.ndarray` ou `None` se nenhum rosto for detectado

**Função `generate_embedding_from_array(img_array)`**
- Versão alternativa que aceita um array numpy ao invés de um caminho de arquivo

---

### `src/qdrant_manager.py` — Gerenciador do banco vetorial

Encapsula toda a comunicação com o Qdrant via HTTP na porta `6333`.

**Classe `QdrantFaceManager`**

| Método | O que faz |
|---|---|
| `__init__()` | Conecta ao Qdrant e cria a coleção `faces` se não existir |
| `add_face(embedding, name)` | Cadastra um rosto: gera um UUID, envia o vetor e o nome para o Qdrant |
| `search_face(embedding, top_k)` | Busca os `top_k` rostos mais similares e retorna nome + score |
| `list_all_faces()` | Retorna todos os rostos cadastrados (nome e ID) |
| `delete_collection()` | Apaga todos os dados e recria a coleção vazia |
| `count()` | Retorna o número de rostos cadastrados |

A coleção é criada com `Distance.COSINE`, configurando o Qdrant para usar similaridade de cosseno em todas as buscas.

---

### `docker-compose.yml` — Infraestrutura do Qdrant

Define o container Docker do Qdrant com:

- **Porta 6333**: API REST (usada pelo código Python)
- **Porta 6334**: API gRPC (disponível, mas não usada neste projeto)
- **Volume `./qdrant_storage`**: os dados são salvos localmente, persistindo entre reinicializações do container

---

## Como usar a interface

### Cadastrando uma pessoa

1. Acesse a aba **Cadastrar**
2. Digite o nome da pessoa no campo de texto
3. Faça upload de uma foto clara do rosto (JPG ou PNG)
4. Clique em **Cadastrar**
5. A aplicação mostrará o ID gerado e o tamanho do vetor criado

### Reconhecendo uma pessoa

1. Acesse a aba **Reconhecer**
2. Faça upload de uma foto para identificar
3. Clique em **Reconhecer**
4. O sistema exibirá os 3 rostos mais similares com seus scores
5. Se o melhor score for maior que o threshold configurado, a pessoa é considerada reconhecida

### Ajustando o threshold

O slider na barra lateral controla o **limiar mínimo de confiança** para considerar um reconhecimento válido:

- Valor **alto** (ex: 0.85): mais restritivo, menos falsos positivos, pode não reconhecer a mesma pessoa em ângulos diferentes
- Valor **baixo** (ex: 0.50): mais permissivo, reconhece com mais facilidade, mas pode confundir pessoas parecidas
- **Padrão recomendado**: `0.65`

---

## Conceitos importantes

### O que é um embedding facial?

Um embedding é uma representação matemática de um rosto como um vetor de números. O modelo FaceNet512 foi treinado para que rostos da mesma pessoa gerem vetores parecidos, e rostos de pessoas diferentes gerem vetores distintos, independentemente de iluminação, ângulo ou expressão.

### O que é similaridade de cosseno?

Mede o ângulo entre dois vetores. Vetores que apontam na mesma direção têm cosseno próximo de **1** (muito similares). Vetores perpendiculares têm cosseno **0** (completamente diferentes).

Como os vetores são normalizados (norma = 1), o score retornado pelo Qdrant vai de `0.0` a `1.0`.

### Por que o Qdrant?

Bancos de dados relacionais não são eficientes para buscar "o mais parecido" entre milhares de vetores de alta dimensão. O Qdrant é especializado nesse tipo de busca e usa índices otimizados (HNSW) que permitem encontrar os vetores mais próximos de forma muito rápida, mesmo com milhões de registros.

### Por que os dados ficam em `qdrant_storage/`?

O Docker monta essa pasta local como volume dentro do container. Assim, os dados não ficam dentro do container (que é descartável) mas sim no seu disco, sobrevivendo a reinicializações e atualizações do container.
