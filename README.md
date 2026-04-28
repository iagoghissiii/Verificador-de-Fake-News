# Verificador de Fake News

Uma aplicação web que utiliza Inteligência Artificial (Machine Learning) para classificar notícias e identificar potenciais Fake News, cruzando análise de padrões linguísticos com verificação de credibilidade das fontes (RSS Feeds).

## Como rodar o projeto em outro computador

Como os modelos treinados (`.pkl`) não são enviados para o GitHub devido ao seu tamanho, você precisará treiná-los na primeira vez que baixar o projeto em um computador novo. Siga os passos abaixo:

### 1. Pré-requisitos
- **Python** (recomendado versão 3.10 ou superior) instalado na máquina.
- **Git** instalado.

### 2. Clonar o Repositório
Abra o terminal (ou Prompt de Comando/PowerShell) e execute:
```bash
git clone https://github.com/iagoghissiii/Verificador-de-Fake-News.git
cd Verificador-de-Fake-News
```

### 3. Instalar Dependências
É altamente recomendado criar um ambiente virtual antes de instalar as dependências.
```bash
# Criar ambiente virtual
python -m venv venv

# Ativar ambiente virtual
# No Windows:
venv\Scripts\activate
# No Linux/Mac:
source venv/bin/activate

# Instalar bibliotecas
pip install -r requirements.txt
```

### 4. Treinar o Modelo de Machine Learning
Como os modelos não vêm com o download, você precisa gerar o seu próprio modelo localmente com base na pasta `data/` que já está no projeto. Isso criará a pasta `models/` e os arquivos `.pkl`.

```bash
# Opcional (se tiver problemas de encoding no Windows)
$env:PYTHONIOENCODING = "utf-8"

# Treinar o modelo
python train_model.py
```
Aguarde alguns segundos. Ao terminar, você verá uma mensagem informando as métricas de acurácia e calibração.

### 5. Iniciar o Servidor Web (Flask)
Com o modelo treinado, agora é só iniciar a aplicação web:
```bash
python app.py
```

### 6. Acessar no Navegador
Abra o seu navegador e acesse:
**http://127.0.0.1:5000**

Pronto! Você pode clicar no botão "Buscar Notícias" e ver o sistema rodando.

---

## Estrutura do Projeto
- `app.py`: Backend do Flask, lógica de servidor, e lógica da predição final de Fake News.
- `train_model.py`: Script para treinar o modelo de Machine Learning (TF-IDF + Regressão Logística).
- `news_fetcher.py`: Coleta de notícias de Feeds RSS.
- `categorizer.py`: Classifica a notícia em categorias pré-definidas (Ex: Política, Economia).
- `data/`: Dataset usado para treinar o modelo.
- `static/`: Arquivos CSS, Javascript e imagens para a interface da web.
- `templates/`: Arquivos HTML.
