cmake_minimum_required(VERSION 3.20)
project(GeneticRocketLander LANGUAGES CXX)

# Setăm standardul C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Includem folderele cu headere
include_directories(include src)

# Colectăm toate fișierele sursă
file(GLOB_RECURSE SOURCES "src/*.cpp")

# Cream executabilul
add_executable(rocket_sim ${SOURCES})

# Dacă ai librării externe (ca nlohmann_json), CMake le va vedea în /include