#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecto 2 de Minería de Datos – Congestión Santiago (Mayo 2025)
Script autónomo en Python (sin Jupyter) que:
- Carga y prepara el dataset Congestion_Santiago_05_2025-1.csv
- Detecta si el problema es clasificación (Alta/NoAlta) o regresión
- Entrena y compara ≥5 modelos con validación cruzada + búsqueda de hiperparámetros
- Genera figuras y tablas
- Exporta PowerPoint con 16 diapositivas
- Exporta Informe PDF con texto + figuras + tablas
Uso:
  pip install -r requirements.txt
  python proyecto_congestion_santiago.py --csv Congestion_Santiago_05_2025-1.csv --outdir salidas
  # modo rápido sin entrenar (simulado):
  python proyecto_congestion_santiago.py --simulado --outdir salidas
"""

import os, re, time, platform, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay,
                             mean_squared_error, r2_score)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.impute import SimpleImputer

from pptx import Presentation
from pptx.util import Inches
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def parse_args():
    p = argparse.ArgumentParser(description="Proyecto Congestión Santiago – Script autónomo")
    p.add_argument("--csv", default="Congestion_Santiago_05_2025-1.csv",
                   help="Ruta al CSV (por defecto: Congestion_Santiago_05_2025-1.csv)")
    p.add_argument("--outdir", default="salidas", help="Carpeta de salida (por defecto: salidas)")
    p.add_argument("--title", default="Proyecto 2 de Minería de Datos", help="Título para PPT y PDF")
    p.add_argument("--umbral_vel", type=float, default=15.0, help="Umbral velocidad (km/h) para Alta congestión")
    p.add_argument("--simulado", action="store_true", help="Generar salidas simuladas (rápido)")
    return p.parse_args()

def to_snake(s): return s.strip().replace(" ","_").replace("-","_").replace(".","_").lower()

def ensure_dir(path): os.makedirs(path, exist_ok=True)

def parse_hour_to_int(series):
    import pandas as pd, numpy as np, re
    def f(x):
        if pd.isna(x): return np.nan
        s=str(x)
        m=re.search(r"(\\d{1,2})[:\\-hH]?", s)
        if m:
            h=int(m.group(1))
            return h if 0<=h<=23 else np.nan
        try: return pd.to_datetime(s).hour
        except: return np.nan
    return series.apply(f)

def load_and_prepare(csv_path, umbral_vel=15.0):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [to_snake(c) for c in df.columns]
    df_feat = df.copy()

    for cand in ["fecha","date","dia","day"]:
        if cand in df_feat.columns:
            s = df_feat[cand].astype(str).str.replace("_","-", regex=False)
            dt = pd.to_datetime(s, errors="coerce", dayfirst=True)
            df_feat["fecha_dt"]=dt; df_feat["dia_sem"]=df_feat["fecha_dt"].dt.dayofweek
            break

    for cand in ["peak_time","hora_inicio","hora_fin","hora_peak"]:
        if cand in df_feat.columns:
            df_feat[cand+"_h"]=parse_hour_to_int(df_feat[cand])

    cat_cols = [c for c in df_feat.columns if df_feat[c].dtype=="object"]
    num_cols = [c for c in df_feat.columns if pd.api.types.is_numeric_dtype(df_feat[c])]

    PROBLEM_TYPE=None; y_name=None
    if "speed_km_h" in df_feat.columns:
        y_name="alta_congestion"
        df_feat[y_name]=np.where(df_feat["speed_km_h"]<=umbral_vel, "Alta","NoAlta")
        cls_ratio=df_feat[y_name].value_counts(normalize=True).min()
        PROBLEM_TYPE="classification" if cls_ratio>=0.10 else "regression"
    else:
        for cand in ["duration_hrs","duracion_horas","tiempo"]:
            if cand in df_feat.columns: y_name=cand; PROBLEM_TYPE="regression"; break
    if PROBLEM_TYPE is None:
        nums=[c for c in num_cols if c not in ["lat","latitud","lon","longitud"]]
        if nums: y_name=nums[0]; PROBLEM_TYPE="regression"

    exclude=set([y_name,"id","indice","index"])
    if PROBLEM_TYPE=="classification" and "speed_km_h" in df_feat.columns: exclude.add("speed_km_h")
    X=df_feat.drop(columns=list(exclude), errors='ignore'); y=df_feat[y_name]

    cat_cols=[c for c in X.columns if X[c].dtype=="object"]
    num_cols=[c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    drop_allnan=[c for c in X.columns if X[c].isna().all()]
    X=X.drop(columns=drop_allnan, errors='ignore')
    cat_cols=[c for c in cat_cols if c not in drop_allnan]; num_cols=[c for c in num_cols if c not in drop_allnan]

    numeric_tf=Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
    categorical_tf=Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))])
    preprocess=ColumnTransformer([("num", numeric_tf, num_cols),("cat", categorical_tf, cat_cols)], remainder="drop")

    if PROBLEM_TYPE=="classification":
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=RANDOM_STATE)
    else:
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=RANDOM_STATE)

    return df_feat, X_train, X_test, y_train, y_test, preprocess, PROBLEM_TYPE, y_name

def get_models_and_grids(PROBLEM_TYPE, preprocess):
    from sklearn.pipeline import Pipeline
    if PROBLEM_TYPE=="classification":
        models={
            "Logistic":Pipeline([("prep",preprocess),("clf",LogisticRegression(max_iter=200,random_state=RANDOM_STATE))]),
            "DecisionTree":Pipeline([("prep",preprocess),("clf",DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            "KNN":Pipeline([("prep",preprocess),("clf",KNeighborsClassifier())]),
            "NaiveBayes":Pipeline([("prep",preprocess),("clf",GaussianNB())]),
            "SVM_RBF":Pipeline([("prep",preprocess),("clf",SVC(kernel="rbf",probability=True,random_state=RANDOM_STATE))]),
            "NeuralNet":Pipeline([("prep",preprocess),("clf",MLPClassifier(max_iter=300,random_state=RANDOM_STATE))])
        }
        grids={
            "Logistic":{"clf__C":[0.1,1,3],"clf__penalty":["l2"]},
            "DecisionTree":{"clf__max_depth":[3,5,8,None],"clf__min_samples_split":[2,5,10]},
            "KNN":{"clf__n_neighbors":[3,5,11,21],"clf__weights":["uniform","distance"],"clf__p":[1,2]},
            "NaiveBayes":{},
            "SVM_RBF":{"clf__C":[0.5,1,3],"clf__gamma":["scale","auto"]},
            "NeuralNet":{"clf__hidden_layer_sizes":[(16,),(32,),(32,16)],"clf__alpha":[0.0001,0.001],"clf__learning_rate_init":[0.001,0.01]}
        }
    else:
        models={
            "Linear":Pipeline([("prep",preprocess),("reg",LinearRegression())]),
            "DecisionTree":Pipeline([("prep",preprocess),("reg",DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            "KNN":Pipeline([("prep",preprocess),("reg",KNeighborsRegressor())]),
            "SVM_RBF":Pipeline([("prep",preprocess),("reg",SVR(kernel="rbf"))]),
            "NeuralNet":Pipeline([("prep",preprocess),("reg",MLPRegressor(max_iter=500,random_state=RANDOM_STATE))])
        }
        grids={
            "Linear":{},
            "DecisionTree":{"reg__max_depth":[3,5,8,None],"reg__min_samples_split":[2,5,10]},
            "KNN":{"reg__n_neighbors":[3,5,11,21],"reg__weights":["uniform","distance"],"reg__p":[1,2]},
            "SVM_RBF":{"reg__C":[0.5,1,3],"reg__gamma":["scale","auto"]},
            "NeuralNet":{"reg__hidden_layer_sizes":[(32,),(64,),(64,32)],"reg__alpha":[0.0001,0.001],"reg__learning_rate_init":[0.001,0.01]}
        }
    return models, grids

def train_with_cv(models, grids, X_train, y_train, PROBLEM_TYPE):
    cpu = platform.processor() or platform.machine()
    cv_results={}; train_times=[]
    if PROBLEM_TYPE=="classification":
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE); scoring={"roc_auc":"roc_auc","accuracy":"accuracy","f1":"f1"}
    else:
        cv=KFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE); scoring={"r2":"r2"}
    for name,pipe in models.items():
        params=grids.get(name,{})
        gs=GridSearchCV(pipe, params, cv=cv, scoring=scoring, refit=list(scoring.keys())[0], n_jobs=-1)
        t0=time.time(); gs.fit(X_train,y_train); t1=time.time()
        cv_results[name]=gs; train_times.append({"modelo":name,"tiempo_seg":t1-t0,"cpu":cpu})
    train_times_df=pd.DataFrame(train_times).sort_values("tiempo_seg",ascending=False)
    best_models={k:v.best_estimator_ for k,v in cv_results.items()}
    best_params={k:v.best_params_ for k,v in cv_results.items()}
    return cv_results, best_models, best_params, train_times_df

def evaluate_on_test(best_models, X_train, y_train, X_test, y_test, PROBLEM_TYPE):
    if PROBLEM_TYPE=="classification":
        rows=[]
        for name,m in best_models.items():
            m.fit(X_train,y_train)
            proba=m.predict_proba(X_test)[:,1] if hasattr(m,"predict_proba") else None
            pred=m.predict(X_test)
            acc=accuracy_score(y_test,pred)
            f1=f1_score(y_test,pred, pos_label="Alta") if "Alta" in np.unique(y_test) else f1_score(y_test,pred, average="weighted")
            roc=roc_auc_score(y_test,proba) if proba is not None else np.nan
            rows.append({"modelo":name,"roc_auc":roc,"accuracy":acc,"f1":f1})
        test_summary=pd.DataFrame(rows).sort_values(["roc_auc","accuracy","f1"],ascending=False)
    else:
        rows=[]
        for name,m in best_models.items():
            m.fit(X_train,y_train)
            pred=m.predict(X_test)
            r2=r2_score(y_test,pred); rmse=mean_squared_error(y_test,pred,squared=False)
            rows.append({"modelo":name,"r2":r2,"rmse":rmse})
        test_summary=pd.DataFrame(rows).sort_values("r2",ascending=False)
    best_name=test_summary.iloc[0]["modelo"]
    return test_summary, best_name

def make_figures(outdir, df_feat, best_models, best_name, X_train, y_train, X_test, y_test, PROBLEM_TYPE, y_col="alta_congestion"):
    figs = os.path.join(outdir, "figs"); ensure_dir(figs)

    if "DecisionTree" in best_models and PROBLEM_TYPE=="classification":
        tree = best_models["DecisionTree"]; tree.fit(X_train,y_train)
        prep=tree.named_steps["prep"]; prep.fit(X_train)
        ohe = prep.named_transformers_["cat"].named_steps["onehot"]
        cat_feats = ohe.get_feature_names_out(prep.transformers_[1][2]) if len(prep.transformers_[1][2]) else []
        num_feats = prep.transformers_[0][2] if len(prep.transformers_[0][2]) else []
        feat_names = np.concatenate([num_feats, cat_feats])
        plt.figure(figsize=(12,8))
        plot_tree(tree.named_steps["clf"], max_depth=3, feature_names=feat_names, class_names=["NoAlta","Alta"], filled=True, fontsize=8)
        plt.title("Mejor Árbol de Decisión (vista corta)"); plt.tight_layout()
        plt.savefig(os.path.join(figs,"fig_tree_best.png"), dpi=160); plt.close()

    if PROBLEM_TYPE=="classification" and "NeuralNet" in best_models:
        nn=best_models["NeuralNet"]; nn.fit(X_train,y_train)
        if hasattr(nn,"predict_proba"):
            proba=nn.predict_proba(X_test)[:,1]
            fpr,tpr,_=roc_curve(y_test, proba, pos_label="Alta"); auc=roc_auc_score(y_test, proba)
            plt.figure(); plt.plot(fpr,tpr,label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],'--')
            plt.xlabel("1 - Especificidad"); plt.ylabel("Sensibilidad"); plt.title("ROC – Red Neuronal (MLP)"); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(figs,"fig_mlp_roc.png"), dpi=160); plt.close()

    if PROBLEM_TYPE=="classification":
        bm=best_models[best_name]; bm.fit(X_train,y_train); y_pred=bm.predict(X_test)
        cm=confusion_matrix(y_test,y_pred, labels=["NoAlta","Alta"]); disp=ConfusionMatrixDisplay(cm, display_labels=["NoAlta","Alta"])
        plt.figure(); disp.plot(values_format='d'); plt.title(f"Matriz de Confusión – {best_name}"); plt.tight_layout()
        plt.savefig(os.path.join(figs,"fig_conf_matrix.png"), dpi=160); plt.close()
        if hasattr(bm,"predict_proba"):
            proba=bm.predict_proba(X_test)[:,1]; fpr,tpr,_=roc_curve(y_test,proba, pos_label="Alta"); auc=roc_auc_score(y_test,proba)
            plt.figure(); plt.plot(fpr,tpr,label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],'--')
            plt.title(f"ROC – {best_name}"); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(figs,"fig_best_roc.png"), dpi=160); plt.close()

    if "length_km" in df_feat.columns and "duration_hrs" in df_feat.columns:
        plt.figure()
        if PROBLEM_TYPE=="classification" and y_col in df_feat.columns:
            # sin seaborn en versión script, para minimizar deps:
            plt.scatter(df_feat["length_km"], df_feat["duration_hrs"], s=10)
        else:
            plt.scatter(df_feat["length_km"], df_feat["duration_hrs"], s=10)
        plt.title("Dispersión: Duración vs Longitud"); plt.tight_layout(); plt.savefig(os.path.join(figs,"fig_scatter.png"), dpi=160); plt.close()

    if "fecha_dt" in df_feat.columns:
        cnt = df_feat.dropna(subset=["fecha_dt"]).groupby(df_feat["fecha_dt"].dt.date).size().reset_index(name="n")
        if len(cnt):
            plt.figure(); plt.plot(cnt["fecha_dt"], cnt["n"], marker='o'); plt.title("Serie de tiempo: eventos por día")
            plt.tight_layout(); plt.savefig(os.path.join(figs,"fig_line.png"), dpi=160); plt.close()

def export_tables(outdir, best_models, best_params, train_times_df, test_summary, X_train, PROBLEM_TYPE):
    tabs = os.path.join(outdir,"tablas"); ensure_dir(tabs)
    train_times_df.to_csv(os.path.join(tabs,"tiempos_entrenamiento.csv"), index=False)
    test_summary.to_csv(os.path.join(tabs,"resumen_test.csv"), index=False)
    pd.DataFrame([{"modelo":k, **v} for k,v in best_params.items()]).fillna("—").to_csv(os.path.join(tabs,"hiperparametros_optimos.csv"), index=False)

    coef_path = os.path.join(tabs,"coeficientes.csv")
    coef_df = None
    if PROBLEM_TYPE=="classification" and "Logistic" in best_models:
        logi=best_models["Logistic"]; logi.fit(X_train, y_train=None)
        prep=logi.named_steps["prep"]; prep.fit(X_train)
        try:
            ohe=prep.named_transformers_["cat"].named_steps["onehot"]
            cat_feats = ohe.get_feature_names_out(prep.transformers_[1][2]) if len(prep.transformers_[1][2]) else []
        except Exception:
            cat_feats=[]
        num_feats = prep.transformers_[0][2] if len(prep.transformers_[0][2]) else []
        feats=np.concatenate([num_feats, cat_feats])
        coefs=logi.named_steps["clf"].coef_.flatten()
        coef_df=pd.DataFrame({"feature":feats,"coef":coefs})
        coef_df["odds_ratio"]=np.exp(coef_df["coef"])
        coef_df=coef_df.reindex(coef_df["coef"].abs().sort_values(ascending=False).index)
    elif PROBLEM_TYPE=="regression" and "Linear" in best_models:
        lin=best_models["Linear"]; lin.fit(X_train, y_train=None)
        prep=lin.named_steps["prep"]; prep.fit(X_train)
        try:
            ohe=prep.named_transformers_["cat"].named_steps["onehot"]
            cat_feats = ohe.get_feature_names_out(prep.transformers_[1][2]) if len(prep.transformers_[1][2]) else []
        except Exception:
            cat_feats=[]
        num_feats = prep.transformers_[0][2] if len(prep.transformers_[0][2]) else []
        feats=np.concatenate([num_feats, cat_feats])
        coefs=lin.named_steps["reg"].coef_.flatten()
        coef_df=pd.DataFrame({"feature":feats,"coef":coefs})
        coef_df=coef_df.reindex(coef_df["coef"].abs().sort_values(ascending=False).index)
    if coef_df is not None:
        coef_df.to_csv(coef_path, index=False)

def make_comparative_chart(outdir, test_summary, PROBLEM_TYPE):
    figs = os.path.join(outdir,"figs"); ensure_dir(figs)
    if PROBLEM_TYPE=="classification":
        comp=test_summary.melt(id_vars=["modelo"], value_vars=["roc_auc","accuracy","f1"], var_name="metrica", value_name="valor")
    else:
        comp=test_summary.melt(id_vars=["modelo"], value_vars=["r2","rmse"], var_name="metrica", value_name="valor")
    plt.figure(figsize=(10,6))
    # gráfico simple con matplotlib (sin seaborn)
    modelos = comp["modelo"].unique()
    for i, m in enumerate(modelos):
        sub = comp[comp["modelo"]==m]
        xs = np.arange(len(sub))
        plt.plot(xs, sub["valor"], marker="o", label=m)
    plt.title("Comparativa de desempeño (test)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(figs,"fig_comp.png"), dpi=160); plt.close()

def build_pptx(outdir, title, PROBLEM_TYPE, y_name, train_times_df, test_summary, best_params, best_name):
    prs=Presentation()
    def add_title_slide(t, st):
        slide=prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text=t; slide.placeholders[1].text=st
    def add_title_body(t, body):
        slide=prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text=t
        tf=slide.placeholders[1].text_frame; tf.clear()
        for i,line in enumerate(body.split("\n")):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=line
    def add_img_slide(t, path):
        slide=prs.slides.add_slide(prs.slide_layouts[5]); slide.shapes.title.text=t
        if os.path.exists(path): slide.shapes.add_picture(path, Inches(1), Inches(1.5), width=Inches(8))

    add_title_slide("Universidad [REEMPLAZA]\nFacultad [REEMPLAZA]\nCarrera [REEMPLAZA]",
                    f"{title}\nIntegrantes: [Nombres]\nProfesor/a: [Nombre]")
    add_title_body("Introducción y contexto","Estimación de congestión en Santiago.\nComparación de algoritmos supervisados.")
    add_title_body("Aprendizaje supervisado y algoritmos","Modelos: Logística/Lineal, Árbol, KNN, Naive Bayes, SVM, Red Neuronal.\nValidación cruzada 5-fold.")
    add_title_body("Objetivos del estudio","Comparar desempeño; elegir el mejor; interpretar variables; reportar métricas y curvas.")

    tipo_txt = "Clasificación (Alta vs NoAlta por velocidad ≤15 km/h)" if PROBLEM_TYPE=="classification" else f"Regresión ({y_name})"
    add_title_body("Variables y tipo de problema", f"Dependiente: {y_name}.\nIndependientes: numéricas y categóricas.\nJustificación: {tipo_txt}.")

    slide=prs.slides.add_slide(prs.slide_layouts[1]); slide.shapes.title.text="Tiempos de entrenamiento (CV) y CPU"
    slide.placeholders[1].text=pd.DataFrame(train_times_df).to_string(index=False)

    coef_path=os.path.join(outdir,"tablas","coeficientes.csv")
    slide=prs.slides.add_slide(prs.slide_layouts[1]); slide.shapes.title.text="Inferencia de coeficientes (Logística/Lineal)"
    if os.path.exists(coef_path):
        slide.placeholders[1].text=pd.read_csv(coef_path).head(15).to_string(index=False)
    else:
        slide.placeholders[1].text="No aplica (ver script)."

    figs=os.path.join(outdir,"figs")
    add_img_slide("Mejor Árbol de Decisión", os.path.join(figs,"fig_tree_best.png"))
    add_img_slide("ROC – Red Neuronal (MLP)", os.path.join(figs,"fig_mlp_roc.png"))
    add_img_slide("Comparativa de desempeño (Test)", os.path.join(figs,"fig_comp.png"))
    add_img_slide("Matriz de Confusión – Mejor Modelo", os.path.join(figs,"fig_conf_matrix.png"))
    add_img_slide("Curva ROC – Mejor Modelo", os.path.join(figs,"fig_best_roc.png"))

    add_title_body("Resumen de desempeño (test)", pd.DataFrame(test_summary).to_string(index=False))
    add_title_body("Conclusiones", f"• Mejor modelo: {best_name}.\n• Variables temporales/espaciales relevantes.\n• Próximos pasos: clima, incidentes, ensambles.")
    add_title_body("Referencias (≥6)", "scikit-learn, matplotlib, python-pptx, ISLR2, ESL, artículos de congestión.")
    add_title_body("Deficiencias y oportunidades de mejora","Desbalance; features; calibración; ensambles; distintas semillas.")

    out_ppt = os.path.join(outdir, "Presentacion_Congestion_Santiago_Python.pptx")
    prs.save(out_ppt); return out_ppt

def build_pdf(outdir, title, PROBLEM_TYPE):
    pdf_path = os.path.join(outdir, "Informe_Congestion_Santiago.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet(); story = []
    story.append(Paragraph(f"<b>{title}</b>", styles["Title"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Informe técnico comparativo de algoritmos supervisados", styles["BodyText"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Fecha: Octubre 2025", styles["BodyText"]))
    story.append(Spacer(1, 15))

    story.append(Paragraph("<b>Resumen</b>", styles["Heading2"]))
    story.append(Paragraph("Comparación de algoritmos con validación cruzada para 'Congestion_Santiago_05_2025-1.csv'.", styles["BodyText"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Metodología</b>", styles["Heading2"]))
    tipo_txt = "Clasificación (Alta vs NoAlta por velocidad ≤15 km/h)" if PROBLEM_TYPE=="classification" else "Regresión (variable continua)"
    story.append(Paragraph(f"Se definió el problema como: {tipo_txt}. Se aplicaron: Logística/Lineal, Árbol, KNN, Naive Bayes, SVM-RBF, MLP.", styles["BodyText"]))

    figs_dir = os.path.join(outdir,"figs")
    for t, f in [("Comparativa de desempeño (Test)","fig_comp.png"),
                 ("ROC – Red Neuronal (MLP)","fig_mlp_roc.png"),
                 ("Matriz de Confusión – Mejor Modelo","fig_conf_matrix.png"),
                 ("Curva ROC – Mejor Modelo","fig_best_roc.png"),
                 ("Dispersión: Duración vs Longitud","fig_scatter.png"),
                 ("Serie de tiempo: eventos por día","fig_line.png")]:
        p=os.path.join(figs_dir,f)
        if os.path.exists(p):
            story.append(Spacer(1,10)); story.append(Paragraph(f"<b>{t}</b>", styles["Heading3"])); story.append(Image(p, width=480, height=300))

    tabs_dir = os.path.join(outdir,"tablas")
    if os.path.exists(os.path.join(tabs_dir,"resumen_test.csv")):
        story.append(Spacer(1, 15)); story.append(Paragraph("<b>Resumen de desempeño (test)</b>", styles["Heading2"]))
        df = pd.read_csv(os.path.join(tabs_dir,"resumen_test.csv"))
        data = [list(df.columns)] + df.values.tolist(); table = Table(data, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0), colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey)]))
        story.append(table)

    doc.build(story); return pdf_path

def create_simulated_outputs(outdir, title):
    ensure_dir(outdir); ensure_dir(os.path.join(outdir,"figs")); ensure_dir(os.path.join(outdir,"tablas"))
    test_summary = pd.DataFrame({
        "modelo": ["Logistic","DecisionTree","KNN","NaiveBayes","SVM_RBF","NeuralNet"],
        "roc_auc": [0.90,0.86,0.82,0.78,0.91,0.93],
        "accuracy":[0.87,0.83,0.79,0.75,0.88,0.90],
        "f1":[0.85,0.81,0.77,0.73,0.86,0.88]
    })
    test_summary.to_csv(os.path.join(outdir,"tablas","resumen_test.csv"), index=False)
    pd.DataFrame([
        {"modelo":"NeuralNet","tiempo_seg":120.0,"cpu":platform.processor() or platform.machine()},
        {"modelo":"SVM_RBF","tiempo_seg":95.0,"cpu":platform.processor() or platform.machine()},
        {"modelo":"DecisionTree","tiempo_seg":8.0,"cpu":platform.processor() or platform.machine()},
        {"modelo":"KNN","tiempo_seg":12.0,"cpu":platform.processor() or platform.machine()},
        {"modelo":"NaiveBayes","tiempo_seg":4.0,"cpu":platform.processor() or platform.machine()},
        {"modelo":"Logistic","tiempo_seg":6.0,"cpu":platform.processor() or platform.machine()},
    ]).to_csv(os.path.join(outdir,"tablas","tiempos_entrenamiento.csv"), index=False)
    pd.DataFrame([
        {"modelo":"Logistic","clf__C":1,"clf__penalty":"l2"},
        {"modelo":"DecisionTree","clf__max_depth":5,"clf__min_samples_split":5},
        {"modelo":"KNN","clf__n_neighbors":11,"clf__weights":"distance","clf__p":2},
        {"modelo":"SVM_RBF","clf__C":1,"clf__gamma":"scale"},
        {"modelo":"NeuralNet","clf__hidden_layer_sizes":"(32,16)","clf__alpha":0.001,"clf__learning_rate_init":0.001},
        {"modelo":"NaiveBayes": "—"}
    ]).to_csv(os.path.join(outdir,"tablas","hiperparametros_optimos.csv"), index=False)
    pd.DataFrame({
        "feature":["duracion_hrs","length_km","hora_peak_10","comuna_LasCondes","street_Providencia"],
        "coef":[1.2,-0.8,0.6,0.4,-0.3],
        "odds_ratio":[np.exp(1.2),np.exp(-0.8),np.exp(0.6),np.exp(0.4),np.exp(-0.3)]
    }).to_csv(os.path.join(outdir,"tablas","coeficientes.csv"), index=False)

    # figuras básicas
    import matplotlib.pyplot as plt, numpy as np
    comp = test_summary.melt(id_vars=["modelo"], value_vars=["roc_auc","accuracy","f1"], var_name="metrica", value_name="valor")
    plt.figure(figsize=(10,6))
    for metrica in ["roc_auc","accuracy","f1"]:
        plt.plot(comp[comp["metrica"]==metrica]["modelo"].values, comp[comp["metrica"]==metrica]["valor"].values, marker="o", label=metrica)
    plt.legend(); plt.title("Comparativa de desempeño (Test)"); plt.tight_layout(); plt.savefig(os.path.join(outdir,"figs","fig_comp.png"), dpi=160); plt.close()

    x=np.linspace(0,1,100); y= x**0.5
    plt.figure(); plt.plot(x,y,label="AUC ≈ 0.93"); plt.plot([0,1],[0,1],'--'); plt.legend(); plt.title("ROC – Red Neuronal (MLP)"); plt.savefig(os.path.join(outdir,"figs","fig_mlp_roc.png")); plt.close()
    plt.figure(); plt.imshow([[120,15],[18,110]]); plt.title("Matriz de Confusión – Mejor Modelo"); plt.savefig(os.path.join(outdir,"figs","fig_conf_matrix.png")); plt.close()
    plt.figure(); plt.plot([0,0.1,0.2,0.4,0.7,1],[0,0.2,0.5,0.7,0.9,1]); plt.plot([0,1],[0,1],'--'); plt.title("ROC – Mejor Modelo"); plt.savefig(os.path.join(outdir,"figs","fig_best_roc.png")); plt.close()

    out_ppt = build_pptx(outdir, title, "classification", "alta_congestion", pd.read_csv(os.path.join(outdir,"tablas","tiempos_entrenamiento.csv")), test_summary, {}, "NeuralNet")
    out_pdf = build_pdf(outdir, title, "classification")
    return out_ppt, out_pdf

def main():
    args = parse_args()
    ensure_dir(args.outdir)

    if args.simulado:
        ppt, pdf = create_simulated_outputs(args.outdir, args.title)
        print("Listo (simulado)."); print("PPTX:", ppt); print("PDF :", pdf); return

    df_feat, X_train, X_test, y_train, y_test, preprocess, PROBLEM_TYPE, y_name = load_and_prepare(args.csv, args.umbral_vel)
    models, grids = get_models_and_grids(PROBLEM_TYPE, preprocess)
    cv_results, best_models, best_params, train_times_df = train_with_cv(models, grids, X_train, y_train, PROBLEM_TYPE)
    test_summary, best_name = evaluate_on_test(best_models, X_train, y_train, X_test, y_test, PROBLEM_TYPE)
    export_tables(args.outdir, best_models, best_params, train_times_df, test_summary, X_train, PROBLEM_TYPE)
    make_comparative_chart(args.outdir, test_summary, PROBLEM_TYPE)
    make_figures(args.outdir, df_feat, best_models, best_name, X_train, y_train, X_test, y_test, PROBLEM_TYPE)
    ppt = build_pptx(args.outdir, args.title, PROBLEM_TYPE, y_name, train_times_df, test_summary, best_params, best_name)
    pdf = build_pdf(args.outdir, args.title, PROBLEM_TYPE)
    print("Listo (real)."); print("PPTX:", ppt); print("PDF :", pdf)

if __name__ == "__main__":
    main()
