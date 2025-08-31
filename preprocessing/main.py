import utils
import pandas as pd
import preprocessing.utils.utils as pre_ut
import preprocessing.utils.normalize as norm
import preprocessing.utils.features as fea
import preprocessing.utils.harvester as har
import preprocessing.utils.stadistics as stats


DATASET_ID = "ds_2025_08_30_01"


def main():
    # lectura del archivo principal
    base_route = utils.get_route() / "mining" / "document_details.csv"
    df = pre_ut.read_dataset(doc_name="documents_details.csv")
    df["date"] = pre_ut.normalize_date(df["date"])
    list_df = []

    for index, row in df.iterrows():
        print(f"---------------{index}-------------------")
        df_details = {"title": row.title}
        df: pd.DataFrame = pre_ut.load_dataset_from_row(row=row)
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
        df["dataset_id"] = norm.make_dataset_id(name=row.document_name)

        df["pass_type"] = df["password"].map(norm.detect_password_type)
        df_details["password_patterns"] = df["pass_type"].value_counts().to_dict()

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

        print(df.columns)
        df_pass_char = df["password_leet"].map(
            lambda s: stats.basic_detec.class_features(s)
        )
        df = pd.concat(
            [df, pd.DataFrame(list(df_pass_char)).add_prefix("orig_")], axis=1
        )

        # Detección de bigramas y sufijos numérico
        bi = df["password_leet"].map(stats.bigrams.extract_bigram_features_row)
        suf = df["password_leet"].map(stats.digit_suffix.trailing_digit_features)

        df = pd.concat([df, pd.DataFrame(list(bi)), pd.DataFrame(list(suf))], axis=1)

        df_norm = df.drop(
            columns=["password", "password_nfkc", "password_leet"], errors="ignore"
        )
        print(df.columns)
        print(df.head())

        # detecciónde caracterers

        # # Creación de mapas para la creación de índices
        # mapping = pre_ut.build_mapping(df=df, keywords=row.keywords)
        #
        #
        # print(df_norm)
        # print(df_details)

        # df_feat = fea.compute_features(df=df_not_enc, col="password")
        # df_norm = fea.compute_features(df=df_not_enc, col="password_leet")
        # print(df_norm.columns)
        #
        # list_df.append(
        #     {
        #         "dataframe": df,
        #         "df_feat": df_feat,
        #         # "df_norm": df_norm,
        #         "details": df_details,
        #     }
        # )

    return list_df


main()
