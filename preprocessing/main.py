import utils
import sys
import preprocessing.utils.utils as pre_ut
import preprocessing.utils.normalize as norm
import preprocessing.utils.features as fea


def main():
    # lectura del archivo principal

    base_route = utils.get_route() / "mining" / "document_details.csv"
    df = pre_ut.read_dataset(doc_name="documents_details.csv")
    df["date"] = pre_ut.normalize_date(df["date"])
    list_df = []
    for index, row in df.iterrows():
        print(f"---------------{index}-------------------")
        df_details = {"title": row.title}
        df = pre_ut.load_dataset_from_row(row=row)

        for col in df.columns:
            if pre_ut.is_date_column(col):
                df[col] = pre_ut.normalize_date(df[col])

        # agregar fecha del fichero principal como fecha inicial
        if "last_modified_date" in df.columns:
            print(df[["last_modified_date", "creation_date"]].head())

        # Encriptar email
        df = pre_ut.encrypt_email(df=df)

        # Agregar fechas
        df["created_date"] = row.date
        df["created_modified"] = row.date
        df_details["created_date"] = row.date

        # Creación de mapas para la creación de índices
        mapping = pre_ut.build_mapping(df=df, keywords=row.keywords)

        # Aplicación de l33t
        df, df_details["ratio"] = norm.column_normalization(
            df=df, leet_type="PROFILE_A"
        )
        df["pass_type"] = df["password"].map(norm.detect_password_type)
        df_details["password_patterns"] = df["pass_type"].value_counts().to_dict()

        df_feat = fea.compute_features(df=df, col="password")
        df_norm = fea.compute_features(df=df, col="password_leet")

        list_df.append(
            {
                "dataframe": df,
                "df_feat": df_feat,
                "df_norm": df_norm,
                "details": df_details,
            }
        )

    return list_df
