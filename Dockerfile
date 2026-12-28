FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt && useradd --create-home simulator
COPY Sim.py app.py charts.py history_db.py analysis_tools.py ./
COPY advanced/ ./advanced/
COPY .streamlit/config.toml .streamlit/config.toml
COPY --chown=simulator:simulator data/market_inputs.xlsx data/us_returns.csv data/fund_history.csv ./data/
RUN chown simulator:simulator data
USER simulator
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
