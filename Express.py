import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')
import plotly.express as px
import sklearn 


# Import the dataset
data = pd.read_csv('Expresso_processed.csv')


# Add header and Subheader
st.markdown("<h1 style = 'color: #0D5EA6; text-align: center; font-size: 60px; font-family: Monospace'>EXPRESS TELECOM PREDICTION</h1>", unsafe_allow_html = True)
st.markdown("<h4 style = 'margin: -20px; color: #F08B51; text-align: center; font-family: Serif '>Built by BLESSING</h4>", unsafe_allow_html = True)
st.markdown("<br>", unsafe_allow_html=True)


# Add an image
st.image('pngwing.com (16).png')
st.divider()




# Statement Problem
st.markdown("<h2 style = 'color: #DEE8CE; text-align: center; font-family: montserrat '>Background Of Study</h2>", unsafe_allow_html = True)
st.markdown("<p>Telecommunication refers to the exchange of information over distances using electronic means such as telephone, radio, television, internet, and satellite systems. It plays a vital role in connecting individuals, businesses, and governments, enabling the fast transmission of voice, data, and multimedia content across the globe. Moreso, These models are important because they help telecom companies make informed decisions, reduce operational costs, and improve customer satisfaction. For example, predicting churn enables companies to take proactive retention measures, while demand forecasting ensures better network resource allocation.</p>", unsafe_allow_html=True)
st.divider()


# Sidebar design (to put what you want on the side)
st.sidebar.image('pngwing.com (18).png', caption = "Welcome User")



#Markdown is for space
st.sidebar.markdown("<br>", unsafe_allow_html = True)
st.sidebar.markdown("<br>", unsafe_allow_html = True)
st.sidebar.markdown("<br>", unsafe_allow_html = True)
st.divider()
st.header('Project Data')
st.dataframe(data, use_container_width = True)



#user_input
ten = st.sidebar.selectbox('TENURE', data['TENURE'].unique())
mon = st.sidebar.number_input('MONTANT', data['MONTANT'].min(), data['MONTANT'].max())
freq_rec = st.sidebar.number_input('FREQUENCY_RECH', data['FREQUENCE_RECH'].min(), data['FREQUENCE_RECH'].max())
rev = st.sidebar.number_input('REVENUE', data['REVENUE'].min(), data['REVENUE'].max())
arp_seg = st.sidebar.number_input('ARPU_SEGMENT', data['ARPU_SEGMENT'].min(), data['ARPU_SEGMENT'].max())
freq = st.sidebar.number_input('FREQUENCE', data['FREQUENCE'].min(), data['FREQUENCE'].max())
data_vol = st.sidebar.number_input('DATA_VOLUME', data['DATA_VOLUME'].min(), data['DATA_VOLUME'].max())
on_net = st.sidebar.number_input('ON_NET', data['ON_NET'].min(), data['ON_NET'].max())
m_rg = st.sidebar.selectbox('MRG', data['MRG'].unique())
reg = st.sidebar.number_input('REGULARITY', data['REGULARITY'].min(), data['REGULARITY'].max())


#user input dataframe
input_var = pd.DataFrame()
input_var['TENURE'] = [ten]
input_var['MONTANT'] = [mon]
input_var['FREQUENCE_RECH'] = [freq_rec]
input_var['REVENUE'] = [rev]
input_var['ARPU_SEGMENT'] = [arp_seg]
input_var['FREQUENCE'] = [freq]
input_var['DATA_VOLUME'] = [data_vol]
input_var['ON_NET'] = [on_net]
input_var['MRG'] = [m_rg]
input_var['REGULARITY'] = [reg]



st.markdown("<br>", unsafe_allow_html= True)
st.divider()
st.subheader('User Inputs')
st.dataframe(input_var, use_container_width= True)



#import transformer
ten = joblib.load('TENURE_encoder.pkl')
mon = joblib.load('MONTANT_scaler.pkl')
freq_rec = joblib.load('FREQUENCE_RECH_scaler.pkl')
rev = joblib.load('REVENUE_scaler.pkl')
arp_seg = joblib.load('ARPU_SEGMENT_scaler.pkl')
freq = joblib.load('FREQUENCE_scaler.pkl')
data_vol = joblib.load('DATA_VOLUME_scaler.pkl')
on_net = joblib.load('ON_NET_scaler.pkl')
m_rg= joblib.load('MRG_encoder.pkl')
reg = joblib.load('REGULARITY_scaler.pkl')



# tarnsform user input according to training scale and encoding
input_var['TENURE'] =ten.transform(input_var[['TENURE']])
input_var['MONTANT'] = mon.transform(input_var[['MONTANT']])
input_var['FREQUENCE_RECH'] = freq_rec.transform(input_var[['FREQUENCE_RECH']])
input_var['REVENUE'] = rev.transform(input_var[['REVENUE']])
input_var['ARPU_SEGMENT'] = arp_seg.transform(input_var[['ARPU_SEGMENT']])
input_var['FREQUENCE'] = freq.transform(input_var[['FREQUENCE']])
input_var['DATA_VOLUME'] = data_vol.transform(input_var[['DATA_VOLUME']])
input_var['ON_NET'] = on_net.transform(input_var[['ON_NET']])
input_var['MRG'] = m_rg.transform(input_var[['MRG']])
input_var['REGULARITY'] = reg.transform(input_var[['REGULARITY']])



model = joblib.load('Expressdatamodel.pkl')
predict = model.predict(input_var)



if st.button('Check churn status'):
    if predict[0] == 0:
        st.error(f"Unfortunately... Your customer has CHURNEDs!!.")
        st.image('pngwing.com (20).png', width= 300)
    else:
        st.success(f"Congratulations... Your Customer stays!!")
        st.image('pngwing.com (19).png', width= 300)
        st.balloons()



