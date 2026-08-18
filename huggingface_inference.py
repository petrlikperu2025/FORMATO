"""
Aplicación de Inferencia con Hugging Face
==========================================

Este script demuestra cómo consultar modelos de Hugging Face utilizando InferenceClient.
Está diseñado para estudiantes universitarios que desean aprender sobre APIs de IA.

Requisitos:
- pip install huggingface-hub python-dotenv

Uso:
- Configura tu HF_TOKEN en un archivo .env
- Ejecuta: python huggingface_inference.py
"""

# ============================================================================
# SECCIÓN 1: IMPORTACIONES
# ============================================================================
# Importamos las librerías necesarias para la aplicación

import os
import sys
from typing import Optional
from dotenv import load_dotenv
from huggingface_hub import InferenceClient


# ============================================================================
# SECCIÓN 2: CONFIGURACIÓN Y VARIABLES GLOBALES
# ============================================================================
# Aquí cargamos las variables de entorno y configuramos parámetros

# Cargar variables de entorno desde archivo .env
load_dotenv()

# Obtener el token de Hugging Face desde variable de entorno
# IMPORTANTE: Nunca hardcodees tokens en el código. Siempre usa variables de entorno.
HF_TOKEN = os.getenv("HF_TOKEN")

# Configuración de modelos disponibles
# Puedes cambiar estos valores según el modelo que quieras usar
MODELOS_DISPONIBLES = {
    "texto": "mistral-7b-instruct-v0.3",  # Modelo para generar texto
    "traduccion": "Helsinki-NLP/opus-mt-es-en",  # Modelo para traducción
    "resumen": "facebook/bart-large-cnn",  # Modelo para resumir texto
}

# Parámetros por defecto para la generación de texto
PARAMETROS_GENERACION = {
    "max_new_tokens": 200,  # Máximo número de tokens a generar
    "temperature": 0.7,  # Creatividad (0-1, más alto = más creativo)
    "top_p": 0.95,  # Núcleo de muestreo (diversidad)
}


# ============================================================================
# SECCIÓN 3: FUNCIONES DE VALIDACIÓN
# ============================================================================
# Estas funciones verifican que todo esté configurado correctamente

def validar_token() -> bool:
    """
    Valida que el token de Hugging Face esté configurado.
    
    Returns:
        bool: True si el token existe, False en caso contrario
    
    Explicación:
    - Esta función verifica que HF_TOKEN no sea None
    - Es importante validar esto antes de intentar conectar
    - Devuelve un booleano para facilitar el control de flujo
    """
    if not HF_TOKEN:
        print("❌ ERROR: HF_TOKEN no está configurado")
        print("   Debes:")
        print("   1. Crear un archivo '.env' en la raíz del proyecto")
        print("   2. Agregar: HF_TOKEN=tu_token_aquí")
        print("   3. Obtén tu token en: https://huggingface.co/settings/tokens")
        return False
    
    print("✅ Token de Hugging Face validado correctamente")
    return True


def validar_conectividad(cliente: InferenceClient) -> bool:
    """
    Prueba la conectividad con la API de Hugging Face.
    
    Args:
        cliente (InferenceClient): Cliente configurado para Hugging Face
    
    Returns:
        bool: True si la conexión es exitosa, False en caso contrario
    
    Explicación:
    - Intenta obtener información del modelo
    - Si falla, captura la excepción y devuelve False
    - Esto ayuda a diagnosticar problemas de conexión
    """
    try:
        print("\n🔍 Probando conectividad con Hugging Face...")
        # Intentamos hacer una consulta simple para verificar la conexión
        cliente.get_model_info(model_id=MODELOS_DISPONIBLES["texto"])
        print("✅ Conexión exitosa con Hugging Face")
        return True
    except Exception as e:
        print(f"❌ Error de conectividad: {str(e)}")
        print("   Verifica:")
        print("   - Tu token es válido")
        print("   - Tienes conexión a internet")
        print("   - El modelo existe y está disponible")
        return False


# ============================================================================
# SECCIÓN 4: FUNCIONES DE GENERACIÓN DE TEXTO
# ============================================================================
# Estas funciones consultan el modelo de IA

def generar_texto(
    cliente: InferenceClient,
    prompt: str,
    modelo: Optional[str] = None,
    **kwargs
) -> Optional[str]:
    """
    Genera texto usando un modelo de Hugging Face.
    
    Args:
        cliente (InferenceClient): Cliente configurado de Hugging Face
        prompt (str): Texto inicial para que el modelo continúe
        modelo (str, optional): ID del modelo a usar. Por defecto usa el configurado
        **kwargs: Parámetros adicionales (max_new_tokens, temperature, etc.)
    
    Returns:
        Optional[str]: Texto generado, o None si hay error
    
    Explicación:
    - Recibe un "prompt" (indicación) que el modelo debe completar
    - Usa parámetros configurables para controlar la salida
    - Captura errores específicos para mejor diagnóstico
    - Devuelve None si algo sale mal (patrón de manejo de errores)
    """
    if not modelo:
        modelo = MODELOS_DISPONIBLES["texto"]
    
    # Combinar parámetros por defecto con los proporcionados
    parametros = {**PARAMETROS_GENERACION, **kwargs}
    
    try:
        print(f"\n📤 Enviando solicitud al modelo: {modelo}")
        print(f"   Prompt: '{prompt}'")
        
        # Realizar la consulta al modelo
        # text_generation es el método para generar texto
        respuesta = cliente.text_generation(
            prompt=prompt,
            model=modelo,
            max_new_tokens=parametros.get("max_new_tokens"),
            temperature=parametros.get("temperature"),
            top_p=parametros.get("top_p"),
        )
        
        print("✅ Respuesta recibida del modelo")
        return respuesta
    
    except Exception as e:
        # Manejo específico de diferentes tipos de errores
        if "401" in str(e):
            print("❌ Error 401: Token inválido o expirado")
        elif "429" in str(e):
            print("❌ Error 429: Demasiadas solicitudes. Espera antes de reintentar")
        elif "500" in str(e):
            print("❌ Error 500: Error del servidor de Hugging Face")
        else:
            print(f"❌ Error al generar texto: {str(e)}")
        
        return None


def hacer_pregunta(
    cliente: InferenceClient,
    pregunta: str,
    contexto: Optional[str] = None
) -> Optional[str]:
    """
    Formula una pregunta a un modelo de lenguaje.
    
    Args:
        cliente (InferenceClient): Cliente configurado
        pregunta (str): La pregunta a formular
        contexto (str, optional): Contexto adicional para la pregunta
    
    Returns:
        Optional[str]: Respuesta del modelo
    
    Explicación:
    - Esta es una función auxiliar que simplifica hacer preguntas
    - Construye un prompt formateado apropiadamente
    - Llama a generar_texto internamente
    """
    # Construir prompt con formato de pregunta-respuesta
    if contexto:
        prompt = f"Contexto: {contexto}\n\nPregunta: {pregunta}\nRespuesta:"
    else:
        prompt = f"Pregunta: {pregunta}\nRespuesta:"
    
    return generar_texto(cliente, prompt)


def resumir_texto(
    cliente: InferenceClient,
    texto: str,
    max_tokens: int = 100
) -> Optional[str]:
    """
    Resume un texto usando un modelo especializado.
    
    Args:
        cliente (InferenceClient): Cliente configurado
        texto (str): Texto a resumir
        max_tokens (int): Máximo de tokens en el resumen
    
    Returns:
        Optional[str]: Resumen del texto
    
    Explicación:
    - Utiliza un modelo específico para resumir
    - Limita la longitud del resumen con max_tokens
    - Es útil para procesar textos largos
    """
    try:
        print(f"\n📝 Resumiendo texto ({len(texto)} caracteres)...")
        
        # Usar el modelo BART para resumir
        respuesta = cliente.summarization(
            text=texto,
            model=MODELOS_DISPONIBLES["resumen"],
            max_length=max_tokens,
        )
        
        print("✅ Resumen completado")
        return respuesta[0]["summary_text"] if respuesta else None
    
    except Exception as e:
        print(f"❌ Error al resumir: {str(e)}")
        return None


# ============================================================================
# SECCIÓN 5: FUNCIÓN PRINCIPAL
# ============================================================================
# Aquí se ejecuta toda la aplicación

def main():
    """
    Función principal que orquesta la aplicación.
    
    Explicación del flujo:
    1. Valida que el token esté configurado
    2. Crea el cliente de Hugging Face
    3. Prueba la conectividad
    4. Ejecuta ejemplos de uso
    5. Maneja errores en cada paso
    """
    
    print("=" * 70)
    print("🤖 APLICACIÓN DE INFERENCIA CON HUGGING FACE")
    print("=" * 70)
    
    # PASO 1: Validar token
    print("\n[1/4] Validando configuración...")
    if not validar_token():
        sys.exit(1)  # Salir si no hay token
    
    # PASO 2: Crear cliente
    print("\n[2/4] Creando cliente de Hugging Face...")
    try:
        cliente = InferenceClient(api_key=HF_TOKEN)
        print("✅ Cliente creado exitosamente")
    except Exception as e:
        print(f"❌ Error al crear cliente: {str(e)}")
        sys.exit(1)
    
    # PASO 3: Validar conectividad
    print("\n[3/4] Validando conectividad...")
    if not validar_conectividad(cliente):
        sys.exit(1)
    
    # PASO 4: Ejecutar ejemplos
    print("\n[4/4] Ejecutando ejemplos...")
    print("-" * 70)
    
    # EJEMPLO 1: Generación simple de texto
    print("\n📌 EJEMPLO 1: Generación de Texto")
    print("-" * 70)
    respuesta1 = generar_texto(
        cliente,
        "Python es un lenguaje de programación",
        max_new_tokens=100
    )
    if respuesta1:
        print(f"Resultado:\n{respuesta1}\n")
    
    # EJEMPLO 2: Hacer una pregunta
    print("\n📌 EJEMPLO 2: Responder Pregunta")
    print("-" * 70)
    respuesta2 = hacer_pregunta(
        cliente,
        "¿Cuáles son los beneficios de usar Python para ciencia de datos?"
    )
    if respuesta2:
        print(f"Resultado:\n{respuesta2}\n")
    
    # EJEMPLO 3: Pregunta con contexto
    print("\n📌 EJEMPLO 3: Pregunta con Contexto")
    print("-" * 70)
    contexto = "Python es versátil, tiene muchas librerías y es fácil de aprender"
    respuesta3 = hacer_pregunta(
        cliente,
        "¿Por qué debería aprender este lenguaje?",
        contexto=contexto
    )
    if respuesta3:
        print(f"Resultado:\n{respuesta3}\n")
    
    # EJEMPLO 4: Resumir texto
    print("\n📌 EJEMPLO 4: Resumir Texto")
    print("-" * 70)
    texto_largo = """
    Python es un lenguaje de programación interpretado cuya filosofía 
    hace hincapié en la legibilidad de su código. Se trata de un lenguaje 
    de programación multiparadigma, ya que soporta orientación a objetos, 
    programación imperativa y, en menor medida, programación funcional. 
    Es un lenguaje interpretado, dinámico y multiplataforma.
    """
    respuesta4 = resumir_texto(cliente, texto_largo)
    if respuesta4:
        print(f"Resultado:\n{respuesta4}\n")
    
    print("=" * 70)
    print("✅ Aplicación completada exitosamente")
    print("=" * 70)


# ============================================================================
# SECCIÓN 6: PUNTO DE ENTRADA
# ============================================================================
# Esto asegura que main() se ejecute solo cuando se corre el script directamente

if __name__ == "__main__":
    """
    Explicación de if __name__ == "__main__":
    - __name__ es una variable especial en Python
    - Es "__main__" cuando se ejecuta el archivo directamente
    - Es el nombre del módulo si se importa en otro archivo
    - Esto permite usar el módulo en otros scripts sin ejecutar main()
    """
    try:
        main()
    except KeyboardInterrupt:
        # Captura Ctrl+C para salida elegante
        print("\n\n⛔ Aplicación interrumpida por el usuario")
        sys.exit(0)
    except Exception as e:
        # Captura cualquier error no previsto
        print(f"\n❌ Error inesperado: {str(e)}")
        sys.exit(1)
