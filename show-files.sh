#!/bin/bash

EXTENSIONES=()
RUTAS=()

# Procesar parámetros
while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--type)
      EXTENSIONES+=("$2")
      shift 2
      ;;
    *)
      RUTAS+=("$1")
      shift
      ;;
  esac
done

# Si no hay rutas → usar actual
if [ ${#RUTAS[@]} -eq 0 ]; then
  RUTAS=(".")
fi

echo "📁 Rutas a inspeccionar:"
printf '%s\n' "${RUTAS[@]}"
echo ""

echo "🎯 Extensiones permitidas:"
if [ ${#EXTENSIONES[@]} -eq 0 ]; then
  echo "(ninguna, se mostrarán TODOS los archivos)"
else
  printf '.%s\n' "${EXTENSIONES[@]}"
fi
echo "--------------------------------"


for RUTA in "${RUTAS[@]}"; do
    echo ""
    echo "📁 Árbol de archivos en: $RUTA"
    echo "--------------------------------"
    tree "$RUTA"
    echo ""

    echo "📄 Mostrando contenido de archivos en: $RUTA"
    echo "--------------------------------"

    # Construir filtro find
    if [ ${#EXTENSIONES[@]} -eq 0 ]; then
        FIND_CMD=(find "$RUTA" -type f)
    else
        FIND_CMD=(find "$RUTA" -type f \( )
        for i in "${!EXTENSIONES[@]}"; do
            ext="${EXTENSIONES[$i]}"
            FIND_CMD+=(-iname "*.${ext}")
            if [ $i -lt $(( ${#EXTENSIONES[@]} - 1 )) ]; then
                FIND_CMD+=(-o)
            fi
        done
        FIND_CMD+=(\))
    fi

    # Ejecutar find y mostrar contenido
    "${FIND_CMD[@]}" | while read archivo; do
        echo ""
        echo "===== Archivo: $archivo ====="
        cat "$archivo"
        echo ""
    done
done
