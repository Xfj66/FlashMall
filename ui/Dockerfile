FROM python:3.11-slim

WORKDIR /ui

RUN pip install --no-cache-dir streamlit>=1.40.0 httpx>=0.27.0

COPY ui/app.py ./app.py

EXPOSE 8503

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8503", "--server.headless=true"]