import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- CONFIGURACIÓN VISUAL ---
st.set_page_config(page_title="Dashboard de Proyecciones Bancarias / Analitica de Datos", page_icon="🏦", layout="wide")

# Estilos CSS
st.markdown("""
    <style>
    .main {background-color: #f5f7f9;}
    .stMetric {color: #000000 !important  background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.05) border: 1px solid;}
    </style>
    """, unsafe_allow_html=True)

st.title("🏦 Dashboard de Proyecciones Financieras")

# --- FUNCIONES ---
@st.cache_data
def load_data(file1, file2):
    try:
        def read_file(uploaded_file):
            if uploaded_file.name.endswith('.csv'):
                return pd.read_csv(uploaded_file)
            else:
                return pd.read_excel(uploaded_file)
        
        df_er = read_file(file1)
        df_cart = read_file(file2)
        return df_er, df_cart
    except Exception as e:
        return None, None

def clean_timeseries(df, rubro_name):
    """Busca la fila exacta y limpia las fechas"""
    # Buscar la fila donde la columna 'Descripcion' coincide con el rubro
    row = df[df['Descripcion'] == rubro_name]
    if row.empty:
        return None
    
    # Extraer solo columnas de fechas (que tengan '20' en el nombre y no sean Totales)
    date_cols = [c for c in df.columns if '20' in c and 'Total' not in c and 'Unnamed' not in c]
    
    # Crear serie
    values = row[date_cols].values.flatten()
    values = pd.to_numeric(values, errors='coerce')
    
    # Crear índice de fechas (Asumiendo inicio Ene 2020)
    dates = pd.date_range(start='2020-01-01', periods=len(values), freq='MS')
    
    ts = pd.DataFrame({'Fecha': dates, 'Monto': values})
    return ts.dropna().set_index('Fecha')

# --- SIDEBAR ---
with st.sidebar:
    st.header("📂 Carga de Datos")
    uploaded_er = st.file_uploader("Estado de Resultados", type=["csv", "xlsx"])
    uploaded_cartera = st.file_uploader("Cartera de Crédito", type=["csv", "xlsx"])

# --- APP PRINCIPAL ---
if uploaded_er and uploaded_cartera:
    er_df, cartera_df = load_data(uploaded_er, uploaded_cartera)
    
    # Obtenemos la lista de rubros reales del archivo para el selector
    lista_rubros = er_df['Descripcion'].dropna().unique().tolist()
    
    tab1, tab2, tab3 = st.tabs(["📊 Proyección Ingresos/Gastos", "🏗️ Activos (Cartera)", "📋 Datos Completos"])

    # --- PESTAÑA 1: SERIES DE TIEMPO ---
    with tab1:
        c1, c2 = st.columns([1, 3])
        with c1:
            st.subheader("Parámetros")
            rubro_seleccionado = st.selectbox("Seleccione Cuenta Contable:", lista_rubros, index=0)
            horizonte = st.slider("Meses a proyectar:", 6, 24, 12)
            confianza = st.slider("Intervalo de Confianza (%)", 80, 99, 95)
            st.info("Modelo: Holt-Winters (Aditivo)")

        with c2:
            ts_df = clean_timeseries(er_df, rubro_seleccionado)
            
            if ts_df is not None and len(ts_df) > 10:
                try:
                    # Modelo Forecast
                    model = ExponentialSmoothing(ts_df['Monto'], seasonal='add', seasonal_periods=12, trend='add').fit()
                    forecast = model.forecast(steps=horizonte)
                    
                    # Intervalos de confianza simulados
                    std_dev = ts_df['Monto'].std()
                    lower_bound = forecast - (std_dev * (1 - confianza/100))
                    upper_bound = forecast + (std_dev * (1 - confianza/100))

                    # Gráfico
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ts_df.index, y=ts_df['Monto'], name='Histórico', line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, name='Proyección', line=dict(color='green', dash='dash')))
                    fig.add_trace(go.Scatter(x=forecast.index, y=upper_bound, mode='lines', line=dict(width=0), showlegend=False))
                    fig.add_trace(go.Scatter(x=forecast.index, y=lower_bound, mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0, 255, 0, 0.1)', name=f'Confianza {confianza}%'))

                    st.plotly_chart(fig, use_container_width=True)
                    
                    # --- AQUÍ ESTÁ EL ARREGLO: TABLA DE DATOS ---
                    st.divider()
                    st.subheader("📅 Detalle Mensual de la Proyección")
                    
                    # Creamos un DataFrame limpio para mostrar
                    df_detalle = pd.DataFrame({
                        "Mes Proyectado": forecast.index,
                        "Monto Estimado": forecast.values,
                        "Escenario Pesimista": lower_bound.values,
                        "Escenario Optimista": upper_bound.values
                    })
                    
                    # Formato visual de la tabla (Coloreado y Moneda)
                    st.dataframe(
                        df_detalle.style.format({
                            "Monto Estimado": "${:,.2f}",
                            "Escenario Pesimista": "${:,.2f}",
                            "Escenario Optimista": "${:,.2f}"
                        }),
                        use_container_width=True
                    )

                    # KPI Final
                    st.metric("Total Acumulado (Periodo Seleccionado)", f"${forecast.sum():,.2f}")
                    
                except Exception as e:
                    st.error(f"No se pudo modelar este rubro (posiblemente pocos datos o ceros): {e}")
            else:
                st.warning("Selecciona un rubro con datos numéricos históricos suficientes.")

    # --- PESTAÑA 2: CARTERA ---
    with tab2:
        st.subheader("Análisis de Cartera de Crédito")
        colA, colB = st.columns(2)
        meta_ingreso = colA.number_input("Meta de Ingreso Mensual ($)", value=30000000.0)
        tasa_nuevas = colB.number_input("Tasa Nuevas Colocaciones (%)", value=8.5)
        
        if st.button("Ejecutar Proyección Cartera"):
            # Limpieza fechas
            cartera_df['FECHA_VENC_STR'] = pd.to_numeric(cartera_df['FECHA DE VENCIMIENTO'], errors='coerce').fillna(0).astype(int).astype(str)
            cartera_df['FECHA_VENC_DT'] = pd.to_datetime(cartera_df['FECHA_VENC_STR'], format='%Y%m%d', errors='coerce')
            snapshot_date = pd.Timestamp('2025-10-13')
            
            activa = cartera_df[(cartera_df['ESTATUS'] == 'VIGENTE') & (cartera_df['FECHA_VENC_DT'] > snapshot_date)]
            
            saldo = activa['SALDO A CAPITAL'].sum()
            tasa_pond = (activa['SALDO A CAPITAL'] * activa['TASA DE INTERES']).sum() / saldo
            
            fechas = pd.date_range(start=snapshot_date, periods=12, freq='MS')
            flujo_actual = []
            flujo_nuevo = []
            
            saldo_rem = saldo
            for _ in range(12):
                int_actual = saldo_rem * (tasa_pond/100)/12
                flujo_actual.append(int_actual)
                necesidad = max(0, meta_ingreso - int_actual)
                flujo_nuevo.append(necesidad)
                saldo_rem *= 0.96 
            
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=fechas, y=flujo_actual, name='Cartera Actual', marker_color='#1f77b4'))
            fig2.add_trace(go.Bar(x=fechas, y=flujo_nuevo, name='Nuevas Ventas (GAP)', marker_color='#ff7f0e'))
            fig2.update_layout(barmode='stack', title="Ingresos: Base vs Meta")
            st.plotly_chart(fig2, use_container_width=True)
            
            # Tabla de Cartera también
            st.write("#### Detalle Numérico")
            df_cart_proj = pd.DataFrame({"Fecha": fechas, "Cartera Actual": flujo_actual, "Meta Nuevas": flujo_nuevo})
            st.dataframe(df_cart_proj.style.format({"Cartera Actual": "${:,.2f}", "Meta Nuevas": "${:,.2f}"}), use_container_width=True)

    # --- PESTAÑA 3: DATA CRUDA ---
    with tab3:
        st.markdown("### Vista Completa del Archivo")
        st.dataframe(er_df, use_container_width=True) 

else:
    st.info("Sube los archivos CSV o Excel para comenzar.")