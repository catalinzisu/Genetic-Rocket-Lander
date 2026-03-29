cmake_minimum_required(VERSION 3.20)
project(GeneticRocketLander LANGUAGES CXX)

# 1. Forțăm modul Release pentru optimizări de viteză
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 2. Standard C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 3. Căutăm OpenMP (Pentru Multi-threading / Toate nucleele CPU)
find_package(OpenMP REQUIRED)

# 4. Includem folderele (Header + Source)
include_directories(include src)

# 5. Colectăm toate fișierele sursă .cpp
file(GLOB_RECURSE SOURCES "src/*.cpp")

# 6. Creăm executabilul
add_executable(rocket_sim ${SOURCES})

# 7. Aplicăm flag-urile de "Rachetă" (Specifice compilatorului)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rocket_sim PRIVATE 
        $<$<CONFIG:Release>:-O3 -march=native -ffast-math -fopenmp>
    )
elseif(MSVC)
    target_compile_options(rocket_sim PRIVATE 
        $<$<CONFIG:Release>:/O2 /fp:fast /openmp>
    )
endif()

# 8. Legăm librăria OpenMP de proiectul nostru
target_link_libraries(rocket_sim PRIVATE OpenMP::OpenMP_CXX)