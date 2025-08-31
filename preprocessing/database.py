from typing import List
from elasticsearch import Elasticsearch
import os
import utils as g_utils
from dotenv import load_dotenv

load_dotenv()

main_mapping = {}


def connect_elasticsearch():
    """
    Conectarse a elasticsearch segun la configuración de .env
        Return:
            - es (Elasticsearch): Objeto con acceso a elasticsearch
    """
    es = Elasticsearch(
        f"https://{os.getenv('ESHOST', '')}:{os.getenv('PORT', '')}",
        basic_auth=(os.getenv("ESUSER", ""), os.getenv("ESPASS", "")),
        ca_certs=str(g_utils.get_route() / os.getenv("ES_CA_CERT", "")),
    )
    print(str(g_utils.get_route() / os.getenv("ES_CA_CERT", "")))

    return es


def check_index(es: Elasticsearch, mapping: dict, name: str):
    """
    Comprobar si existe el indice y crearlo en caso de ser necesario
    con un mapping específico
        Parameters:
            - es (Elasticsearch): Objeto con las credenciales y acceso a elasticsearch
            - mapping (dict): Diccionario con las keywords
            - name (str): nombre del indice
        Return:
            - None
    """
    if not es.indices.exists(index=name):
        es.indices.create(index=name, body=mapping)
        print(f"Indice {name} no encontrado, creando indice")
    print(f"Indice {name} encontrado")


def save_registres_elasticsearch(registres: List[dict], mapping: dict):
    """
    Guardar los datos almacenados en el dataset
        Parameters:
            - registres (List[dict]): Registros a almacenar del dataset
            - mapping (dict): Lista de las keywords asociadas al dataset
        Return:
            - None
    """
    es = connect_elasticsearch()
    profiles_index = os.getenv("ES_INDEX", "")

    check_index(es=es, mapping=mapping, name=profiles_index)

    for registre in registres:
        es.index(index=profiles_index, document=registre)
