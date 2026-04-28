import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="SmartMove PRO - INF 232", page_icon="🚗", layout="wide")

# --- INITIALISATION DES DONNÉES (Session State) ---
if 'db_trajets' not in st.session_state:
    data = {
        'Depart': ['Nkolmesseng', 'Ngousso', 'Mvan', 'Poste', 'Bastos'],
        'Arrivee': ['Poste', 'Bastos', 'Centre', 'Ngousso', 'Mvan'],
        'Distance': [7.5, 4.2, 12.0, 5.8, 8.1],
        'Heure': [7, 8, 17, 12, 18],
        'Trafic': [3, 2, 3, 1, 3], # 1:Faible, 2:Moyen, 3:Elevé
        'Temps': [45, 20, 65, 15, 40],
        'Cout': [500, 300, 1000, 250, 700],
        'Type': ['Moyen', 'Rapide', 'Lent', 'Rapide', 'Moyen']
    }
    st.session_state.db_trajets = pd.DataFrame(data)

# --- FONCTION : GRAPHIQUES DYNAMIQUES ---
def afficher_visualisations():
    df = st.session_state.db_trajets
    if not df.empty:
        st.markdown("### 📈 Visualisation Dynamique")
        c1, c2 = st.columns(2)
        with c1:
            # Régression simple visuelle (Distance vs Temps)
            fig1 = px.scatter(df, x="Distance", y="Temps", color="Trafic", 
                             trendline="ols", title="Corrélation Distance / Temps",
                             template="plotly_dark")
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            # Analyse des coûts
            fig2 = px.bar(df, x="Depart", y="Cout", color="Type",
                         title="Analyse des Coûts par Trajet", template="plotly_dark")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Aucune donnée à afficher pour le moment.")

# --- NAVIGATION ---
st.sidebar.title("SmartMove ")
st.sidebar.markdown("---")
menu = st.sidebar.radio("Navigation", ["Tableau de bord", "Collecte & Gestion", "Analyses Avancées", "Prédictions"])

# --- PAGE 1: TABLEAU DE BORD ---
if menu == "Tableau de bord":
    st.title("📊 Analyse Descriptive des Données")
    
    # Guide d'utilisation
    with st.expander("📖 Guide d'utilisation de SmartMove (Cliquez pour lire)"):
        st.markdown("""
        **Bienvenue dans SmartMove ! Voici comment naviguer :**
        1. **Tableau de bord :** Vue d'ensemble de vos statistiques et graphiques.
        2. **Collecte & Gestion :** Ajoutez de nouveaux trajets, modifiez les erreurs ou supprimez des données.
        3. **Analyses Avancées :** Application directe du cours (Régression multiple, PCA, K-Means).
        4. **Prédictions :** Utilisez l'IA entraînée sur vos données pour estimer vos futurs trajets.
        """)

    df = st.session_state.db_trajets
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Trajets", len(df))
    col2.metric("Coût Moyen", f"{int(df['Cout'].mean())} FCFA")
    col3.metric("Temps Moyen", f"{round(df['Temps'].mean(), 1)} min")

    st.divider()
    afficher_visualisations()
    st.write("### 📋 Base de données complète")
    st.dataframe(df, use_container_width=True)

# --- PAGE 2: COLLECTE & GESTION ---
elif menu == "Collecte & Gestion":
    st.title("📥 Gestion de la Base de Données")
    
    # Onglets pour séparer l'ajout de la modification
    tab_ajout, tab_modif = st.tabs(["➕ Ajouter un trajet", "🛠️ Modifier / Supprimer"])
    
    with tab_ajout:
        with st.form("form_collecte", clear_on_submit=True):
            st.subheader("Nouveau Trajet")
            c1, c2 = st.columns(2)
            with c1:
                dep = st.text_input("Quartier de départ")
                arr = st.text_input("Quartier d'arrivée")
                dist = st.number_input("Distance (km)", min_value=0.1, value=5.0)
            with c2:
                hr = st.slider("Heure de départ", 0, 23, 8)
                trafic = st.selectbox("Niveau de trafic", ["Faible", "Moyen", "Elevé"])
                cout = st.number_input("Coût (FCFA)", min_value=100, step=50)
                temps = st.number_input("Temps réel (min)", min_value=1)
            
            submit = st.form_submit_button("🚀 Enregistrer")
            
            if submit:
                t_map = {"Faible": 1, "Moyen": 2, "Elevé": 3}
                vitesse = dist / (temps/60)
                label = "Rapide" if vitesse > 25 else "Lent" if vitesse < 12 else "Moyen"
                
                new_row = pd.DataFrame([{
                    'Depart': dep, 'Arrivee': arr, 'Distance': dist, 'Heure': hr,
                    'Trafic': t_map[trafic], 'Temps': temps, 'Cout': cout, 'Type': label
                }])
                st.session_state.db_trajets = pd.concat([st.session_state.db_trajets, new_row], ignore_index=True)
                st.success("Données enregistrées !")
                st.rerun()

    with tab_modif:
        df = st.session_state.db_trajets
        if not df.empty:
            st.subheader("Modifier une entrée")
            id_trajet = st.selectbox("Sélectionnez le trajet (N°)", df.index, 
                                    format_func=lambda x: f"Trajet {x}: {df.loc[x, 'Depart']} -> {df.loc[x, 'Arrivee']}")
            
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                edit_cout = st.number_input("Modifier Coût (FCFA)", value=int(df.loc[id_trajet, 'Cout']))
            with c_m2:
                edit_temps = st.number_input("Modifier Temps (min)", value=int(df.loc[id_trajet, 'Temps']))
            
            btn_col1, btn_col2 = st.columns(2)
            if btn_col1.button("💾 Sauvegarder les modifications"):
                st.session_state.db_trajets.at[id_trajet, 'Cout'] = edit_cout
                st.session_state.db_trajets.at[id_trajet, 'Temps'] = edit_temps
                st.success("Mise à jour réussie !")
                st.rerun()
            
            if btn_col2.button("🗑️ Supprimer ce trajet", type="primary"):
                st.session_state.db_trajets = st.session_state.db_trajets.drop(id_trajet).reset_index(drop=True)
                st.warning("Trajet supprimé.")
                st.rerun()
        else:
            st.info("Aucune donnée à modifier.")

    st.divider()
    afficher_visualisations()

# --- PAGE 3: ANALYSES AVANCÉES (INF 232) ---
elif menu == "Analyses Avancées":
    st.title("🧠 Application du Programme INF 232 EC2")
    df = st.session_state.db_trajets
    
    if len(df) < 5:
        st.warning("Veuillez collecter au moins 5 trajets pour activer les modèles statistiques.")
    else:
        # 1 & 2. REGRESSIONS
        st.header("1 & 2. Régression Linéaire (Simple & Multiple)")
        X = df[['Distance', 'Trafic', 'Heure']]
        y = df['Temps']
        model_mult = LinearRegression().fit(X, y)
        st.success(f"Précision du modèle (Score R²): {round(model_mult.score(X, y), 3)}")
        st.info(f"Équation prédite : Temps = {round(model_mult.coef_[0],1)}*Distance + {round(model_mult.coef_[1],1)}*Trafic + {round(model_mult.intercept_,1)}")

        # 3. PCA
        st.header("3. Réduction de Dimension (PCA)")
        try:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df[['Distance', 'Trafic', 'Heure', 'Temps', 'Cout']])
            pca = PCA(n_components=2)
            components = pca.fit_transform(scaled_data)
            fig_pca = px.scatter(x=components[:,0], y=components[:,1], color=df['Type'], 
                                title="Projection PCA des trajets (Espace 2D)", template="plotly_dark")
            st.plotly_chart(fig_pca, use_container_width=True)
        except:
            st.error("Erreur lors du calcul de la PCA. Vérifiez vos données.")

        # 4 & 5. CLASSIFICATION ET CLUSTERING
        st.header("4 & 5. Classification Non-Supervisée (K-Means)")
        km = KMeans(n_clusters=3, n_init=10).fit(df[['Distance', 'Temps', 'Cout']])
        df['Cluster'] = km.labels_.astype(str)
        fig_km = px.scatter(df, x="Distance", y="Cout", color="Cluster", title="Groupement automatique des trajets")
        st.plotly_chart(fig_km, use_container_width=True)

# --- PAGE 4: PRÉDICTIONS ---
elif menu == "Prédictions":
    st.title("🔮 Prédiction Intelligente")
    df = st.session_state.db_trajets
    
    if len(df) >= 5:
        # Entraînement du modèle supervisé
        X = df[['Distance', 'Trafic', 'Heure']]
        y = df['Type']
        clf = RandomForestClassifier().fit(X, y)
        
        st.subheader("Simulez votre trajet")
        c1, c2, c3 = st.columns(3)
        dist_p = c1.number_input("Distance prévue", value=5.0)
        traf_p = c2.selectbox("Trafic prévu", [1, 2, 3], format_func=lambda x: ["Faible", "Moyen", "Elevé"][x-1])
        heur_p = c3.slider("Heure prévue", 0, 23, 12)
        
        if st.button("Lancer la prédiction"):
            pred = clf.predict([[dist_p, traf_p, heur_p]])[0]
            st.markdown(f"### Résultat : Le trajet sera probablement **{pred}**")
            if pred == "Lent": st.warning("Conseil : Partez plus tôt ou changez d'itinéraire.")
            else: st.success("Conseil : L'itinéraire semble optimal.")
    else:
        st.error("Besoin de plus de données pour prédire.")

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.caption("© 2024 SmartMove - Projet Étudiant INF 232 EC2")