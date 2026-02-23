# Proyecto YOLO con Docker

Este proyecto contiene una API Flask para servir modelos YOLO y una aplicación Streamlit para interactuar con la API de forma visual.

## Estructura del Proyecto

```
Ejercicios YOLO/
├── api/
│   ├── api.py              # API Flask para YOLO
│   ├── dockerfile.api      # Dockerfile para la API
│   └── requirements.txt    # Dependencias de la API
├── app/
│   ├── app.py              # Aplicación Streamlit
│   ├── dockerfile.app      # Dockerfile para la app
│   └── requirements.txt    # Dependencias de la app
├── Yolo/
│   ├── train_yolo_generic.py  # Script de entrenamiento
│   └── yolov8n.pt          # Modelo YOLO (si existe)
├── docker-compose.yml      # Orquestación de servicios
└── README.md              # Este archivo
```

## Requisitos Previos

- Docker
- Docker Compose

### Instalación de Docker

**Windows:**
1. Descargar Docker Desktop desde [docker.com](https://www.docker.com/products/docker-desktop)
2. Ejecutar el instalador y seguir las instrucciones
3. Reiniciar el sistema si es necesario

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install docker.io docker-compose
sudo systemctl start docker
sudo systemctl enable docker
```

**macOS:**
1. Descargar Docker Desktop desde [docker.com](https://www.docker.com/products/docker-desktop)
2. Instalar siguiendo las instrucciones

## Instalación y Ejecución

### 1. Clonar o descargar el proyecto

```bash
git clone <url-del-repositorio>
cd "Ejercicios YOLO"
```

### 2. Construir y ejecutar con Docker Compose

```bash
# Construir y ejecutar todos los servicios
docker-compose up --build

# O ejecutar en segundo plano
docker-compose up -d --build
```

### 3. Acceder a los servicios

Una vez que los contenedores estén ejecutándose:

- **API YOLO**: http://localhost:8000
- **Aplicación Streamlit**: http://localhost:8501

## Uso de la Aplicación

### API Endpoints

La API Flask expone los siguientes endpoints:

- `GET /`: Página de inicio
- `POST /predict`: Realizar predicciones con YOLO
- `GET /models`: Listar modelos disponibles

### Aplicación Streamlit

1. Abrir http://localhost:8501 en tu navegador
2. Subir una imagen usando la interfaz
3. La aplicación enviará la imagen a la API y mostrará los resultados

## Comandos Útiles

### Gestión de contenedores

```bash
# Ver contenedores en ejecución
docker ps

# Ver logs de un servicio específico
docker-compose logs yolo-api
docker-compose logs yolo-app

# Parar todos los servicios
docker-compose down

# Parar y eliminar volúmenes
docker-compose down -v

# Reconstruir un servicio específico
docker-compose build yolo-api
docker-compose up yolo-api
```

### Desarrollo

```bash
# Ejecutar solo la API
docker-compose up yolo-api

# Ejecutar solo la aplicación Streamlit
docker-compose up yolo-app

# Acceder al contenedor de la API
docker exec -it yolo-api bash

# Acceder al contenedor de la app
docker exec -it yolo-app bash
```

## Configuración

### Variables de Entorno

Puedes modificar las siguientes variables en el `docker-compose.yml`:

- `BACKEND_URL`: URL de la API (por defecto: http://yolo-api:8000)
- `PYTHONUNBUFFERED`: Para ver logs en tiempo real

### Puertos

- API: Puerto 8000 (modificable en docker-compose.yml)
- Streamlit: Puerto 8501 (modificable en docker-compose.yml)

### Modelos YOLO

Los modelos se almacenan en la carpeta `Yolo/` y se montan automáticamente en el contenedor de la API.

## Solución de Problemas

### Error de conexión entre servicios

Si la aplicación Streamlit no puede conectarse a la API:

1. Verificar que ambos contenedores estén ejecutándose:
   ```bash
   docker ps
   ```

2. Verificar los logs:
   ```bash
   docker-compose logs yolo-api
   docker-compose logs yolo-app
   ```

### Problemas de construcción

Si hay errores al construir las imágenes:

```bash
# Limpiar caché de Docker
docker system prune -a

# Reconstruir sin caché
docker-compose build --no-cache
```

### Problemas de permisos (Linux)

```bash
# Agregar usuario al grupo docker
sudo usermod -aG docker $USER

# Reiniciar sesión o ejecutar
newgrp docker
```

## Desarrollo Local

Para desarrollo sin Docker:

### API
```bash
cd api
pip install -r requirements.txt
python api.py
```

### Aplicación Streamlit
```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Contribución

1. Fork el proyecto
2. Crear una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -am 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Crear un Pull Request

## Licencia

Este proyecto está bajo la licencia MIT.