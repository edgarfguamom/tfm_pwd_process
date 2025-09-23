import utils
import pandas as pd
import preprocessing.utils.utils as pre_ut
import preprocessing.utils.normalize as norm
from preprocessing.utils.stadistics.bigrams import extract_bigram_features_row
from preprocessing.utils.stadistics.digit_suffix import trailing_digit_features
from preprocessing.utils.stadistics.basic_detec import class_features


DATASET_ID = "ds_2025_08_30_01"


def main():
    # lectura del archivo principal
    base_route = utils.get_route() / "mining" / "document_details.csv"
    df = pre_ut.read_dataset(doc_name="documents_details.csv")
    df["date"] = pre_ut.normalize_date(df["date"])

    for index, row in df.iterrows():
        print(f"---------------{index}-------------------")
        df_details = {"title": row.title}
        df: pd.DataFrame = pre_ut.load_dataset_from_row(row=row)
        columns_to_drop = [
            col for col in df.columns if col not in ["password", "email"]
        ]
        df = df.drop(columns=columns_to_drop)
        for col in df.columns:
            if pre_ut.is_date_column(col):
                df[col] = pre_ut.normalize_date(df[col])

        # Agregar fechas
        df["created_date"] = row.date
        df["created_modified"] = row.date
        df_details["created_date"] = row.date

        # Trazabilidad, encriptación  y detectar tipo de pass
        email_id = df["email"].map(norm.make_email_id)
        df["password_id"] = df["password"].map(norm.make_password_id)
        df_email = pd.DataFrame(list(email_id))
        df = pd.concat([df.drop(columns=["email"], errors="ignore"), df_email], axis=1)
        print(f"Número de registros {len(df)}")
        df["dataset_id"] = norm.make_dataset_id(name=row.document_name)

        df["pass_type"] = df["password"].map(norm.detect_password_type)
        df_details["password_patterns"] = df["pass_type"].value_counts().to_dict()

        print(f"Número de registros 2: {len(df)}")
        # guardado de datos puros
        df_charge = df.copy()
        df_charge = df_charge.drop(columns=["password"], errors="ignore")
        # first_charge = har.write_partitioned_parquet(
        #     df=df_charge,
        #     dataset_id=DATASET_ID,
        #     stage="minimum",
        #     partition_cols=["dataset_id"],
        #     schema_version="test",
        # )

        # Se filtran las password a solo plaintext
        plain_df = df[df["pass_type"] == "plaintext"].copy()
        hash_df = df[df["pass_type"] != "plaintext"].copy()
        df["model_include"] = df["pass_type"] == "plaintext"
        print(f"texto plano = {len(plain_df)}")
        print(f"hash = {len(hash_df)}")

        # Normalización
        df_norm, df_details["ratio"] = norm.column_normalization(
            df=plain_df, leet_type="PROFILE_A"
        )
        df_details["normalization_metrics"] = {
            "changed_vs_original": df_details["ratio"],
            "changed_vs_norm": float(
                (df_norm["password_leet"] != df_norm["password_norm"]).mean()
            ),
            "share_empty_after_norm": float((df_norm["password_norm"] == "").mean()),
        }

        print("realizando clasificación de features")
        df_pass_char = df_norm["password_leet"].map(lambda s: class_features(s))
        df_norm = pd.concat(
            [df_norm, pd.DataFrame(list(df_pass_char)).add_prefix("orig_")], axis=1
        )

        # Detección de bigramas y sufijos numérico
        bi = df_norm["password_leet"].map(extract_bigram_features_row)
        suf = df_norm["password_leet"].map(trailing_digit_features)

        df = pd.concat(
            [df_norm, pd.DataFrame(list(bi)), pd.DataFrame(list(suf))], axis=1
        )

        # print(df.columns)
        # print("info")
        # p = df.head(1).to_dict()
        # for key, data in p.items():
        #     print(f" {key} - {data}")
        # print(df_details)
        # Seguridad eliminación de contraseña solo patrones
        # df_charge = df.drop(
        #     columns=["password", "password_nfkc", "password_leet"], errors="ignore"
        # )

        # norm_data = har.write_partitioned_parquet(
        #     df=df,
        #     dataset_id=DATASET_ID,
        #     stage="normalized_email_pass",
        #     partition_cols=None,
        #     schema_version="stable",
        # )
        # print(f"datos cargados en el fichero {norm_data}")


main()
