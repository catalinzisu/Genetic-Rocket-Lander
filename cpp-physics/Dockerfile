# ETAPA 1: Build (Bucătarul)
FROM gcc:13 AS builder
RUN apt-get update && apt-get install -y cmake
WORKDIR /app
COPY . .
RUN rm -rf build && mkdir build && cd build && cmake .. && make

# ETAPA 2: Run (Ospătarul - acum folosim tot GCC 13 pentru compatibilitate totală)
FROM gcc:13
WORKDIR /app

# Copiem executabilul
COPY --from=builder /app/build/rocket_sim .

# Creăm folderul pentru date
RUN mkdir data

# Comanda de start
CMD ["./rocket_sim"]