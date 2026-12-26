# HZV en Windows 10 y 11 de 64 bits

1. Pulsa Extraer todo sobre HZV-Windows.zip. Abre la carpeta extraída.
2. Haz doble clic en INICIAR.cmd. La primera vez se descarga Python 3.13 y
   el entorno aislado del conector oficial de Google. Se requiere Internet.
3. En la aplicación de escritorio con Codex, revisa la carpeta local HZV y
   envía el mensaje preparado. Si la aplicación pregunta si confías en la
   carpeta, revisa el paquete antes de conceder el permiso. La configuración de
   MCP solo se carga en proyectos de confianza.
4. Cuando se abra Google Colab en tu navegador, usa la cuenta de la H100 y
   autoriza la conexión con el agente local. Conserva la pestaña abierta.

El iniciador verifica el servidor local y solicita al sistema que abra un chat
nuevo. No utiliza el escritorio de Codex Cloud. La conversación anterior de
Cloud y el chat local tienen sesiones distintas. El archivo CONTINUAR.md
lleva las instrucciones y el contexto necesario.

## Si aparece «OK» y aún no ves la GPU

El mensaje «Google Colab MCP responde en este equipo» confirma que se puede
iniciar el conector. El instalador cierra esa prueba. Abre el chat **local**
del proyecto HZV, envía el mensaje preparado y deja abierta la pestaña de
Google. Si el mensaje está vacío, escribe «Lee CONTINUAR.md y usa hzv_colab
para comprobar la sesión existente sin crear otra máquina».

Si Google tarda más de un minuto y la herramienta devuelve `false`, comprueba
si ya aparecieron las herramientas de Colab en el cliente local. Si siguen
ausentes, reinicia únicamente `hzv_colab` en la configuración de servidores
MCP y vuelve a solicitar la conexión. Si el cliente no incluye esa acción,
cierra y vuelve a abrir Codex local. Conserva el entorno de ejecución de
Colab. La [versión incluida del conector](https://github.com/googlecolab/colab-mcp/blob/b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1/src/colab_mcp/session.py#L67)
aplica un límite de 60 segundos que puede cancelar su tarea de inicio.

Una conexión exitosa puede abrir un cuaderno nuevo. Para confirmar una H100
activa, identifica primero la máquina ya asignada y consulta allí el modelo de
GPU con `nvidia-smi`. Un informe anterior permite validar una ejecución pasada.
El acceso local a Colab se mantiene en la laptop.

## Si la aplicación no se abre

Si ya tienes Codex de escritorio, abre en él la carpeta HZV del paquete
extraído. Inicia un chat local y escribe «Lee CONTINUAR.md y conecta Colab».
Para instalar la aplicación consulta https://developers.openai.com/codex/app/windows

Si no usas la aplicación de escritorio, COLAB-DIRECTO.url abre el cuaderno
en tu navegador. En esa modalidad controlas Colab directamente, sin el agente
MCP local. Si la sesión anterior sigue disponible, revisa primero Archivos y
busca el informe de HZV. Una máquina eliminada pierde sus archivos temporales.

## Recursos y permisos

El conector puede abrir un cuaderno vacío. Confirma la cuenta y la sesión
asignada antes de iniciar una máquina. Una GPU activa puede consumir unidades
de Colab. El iniciador no reserva recursos y no compra unidades.

Se incluye uv para Windows x64 y el código del servidor MCP de Google. Los
archivos de Python y del entorno de este proyecto se guardan en
%LOCALAPPDATA%\HZV-Colab. La configuración se crea solo dentro de
HZV\.codex\config.toml. El programa no cambia el perfil global de Codex ni
pide contraseñas de Google. Para quitarlo, cierra el proyecto y borra la
carpeta extraída y el directorio HZV-Colab de LocalAppData si ya no lo usas.
Guarda primero los informes que desees conservar.

## Referencias

- Google, Colab MCP, revisión b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1
  https://github.com/googlecolab/colab-mcp/tree/b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1
- Google, anuncio y funcionamiento de la conexión local
  https://developers.googleblog.com/announcing-the-colab-mcp-server-connect-any-ai-agent-to-google-colab/
- OpenAI, configuración MCP y enlaces de chat local
  https://developers.openai.com/codex/mcp/
  https://developers.openai.com/codex/app/commands
- Astral, uv 0.14.0 para Windows x64
  https://pypi.org/project/uv/0.14.0/
- Miguel Elías Flores, HZV
  https://github.com/nutmiguelelias-blip/hzv-video-codec/pull/1

## Construcción y comprobación para desarrolladores

En la raíz del repositorio se puede generar un paquete con
python experiments/windows/package.py directorio-nuevo. El ensamblador
verifica las huellas de uv y los archivos de Google antes de empaquetarlos.
En Windows, INICIAR.cmd --check comprueba la preparación y el protocolo MCP
sin abrir el cliente, solicitar una cuenta ni reservar una GPU.
