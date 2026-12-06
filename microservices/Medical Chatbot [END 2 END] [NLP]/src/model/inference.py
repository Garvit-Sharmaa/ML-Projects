import torch
import pickle
import numpy as np
import pandas as pd
import random
import os

from src.model.nnet import NeuralNet
from src.utils.nltk_utils import bag_of_words, tokenize

class ChatbotInference:
    def __init__(self, base_path: str):
        self.device = torch.device('cpu')
        
        # Load intent model
        model_data = torch.load(os.path.join(base_path, "models", "data.pth"), map_location=self.device)
        self.input_size = model_data['input_size']
        self.hidden_size = model_data['hidden_size']
        self.output_size = model_data['output_size']
        self.all_words = model_data['all_words']
        self.tags = model_data['tags']
        self.model_state = model_data['model_state']
        
        self.nlp_model = NeuralNet(self.input_size, self.hidden_size, self.output_size).to(self.device)
        self.nlp_model.load_state_dict(self.model_state)
        self.nlp_model.eval()
        
        # Load CSV data
        self.diseases_description = pd.read_csv(os.path.join(base_path, "data", "symptom_Description.csv"))
        self.diseases_description['Disease'] = self.diseases_description['Disease'].apply(lambda x: x.lower().strip(" "))
        
        self.disease_precaution = pd.read_csv(os.path.join(base_path, "data", "symptom_precaution.csv"))
        self.disease_precaution['Disease'] = self.disease_precaution['Disease'].apply(lambda x: x.lower().strip(" "))
        
        self.symptom_severity = pd.read_csv(os.path.join(base_path, "data", "Symptom-severity.csv"))
        self.symptom_severity = self.symptom_severity.applymap(lambda s: s.lower().strip(" ").replace(" ", "") if type(s) == str else s)
        
        # Load prediction models
        with open(os.path.join(base_path, "data", "list_of_symptoms.pickle"), 'rb') as data_file:
            self.symptoms_list = pickle.load(data_file)
            
        with open(os.path.join(base_path, "models", "fitted_model.pickle2"), 'rb') as modelFile:
            self.prediction_model = pickle.load(modelFile)

    def get_symptom(self, sentence: str):
        sentence_tokens = tokenize(sentence)
        X = bag_of_words(sentence_tokens, self.all_words)
        X = X.reshape(1, X.shape[0])
        X = torch.from_numpy(X)

        output = self.nlp_model(X)
        _, predicted = torch.max(output, dim=1)
        tag = self.tags[predicted.item()]

        probs = torch.softmax(output, dim=1)
        prob = probs[0][predicted.item()].item()

        return tag, prob

    def predict_disease(self, user_symptoms: list):
        if not user_symptoms:
            return random.choice([
                "I can't know what disease you may have if you don't enter any symptoms :)",
                "Meddy can't know the disease if there are no symptoms...",
                "You first have to enter some symptoms!"
            ])
            
        x_test = []
        for each in self.symptoms_list: 
            if each in user_symptoms:
                x_test.append(1)
            else: 
                x_test.append(0)

        x_test = np.asarray(x_test)            
        disease = self.prediction_model.predict(x_test.reshape(1,-1))[0]
        disease = disease.strip(" ").lower()

        description_row = self.diseases_description.loc[self.diseases_description['Disease'] == disease, 'Description']
        description = description_row.iloc[0] if not description_row.empty else "No description available."
        
        precaution_row = self.disease_precaution[self.disease_precaution['Disease'] == disease]
        if not precaution_row.empty:
            precautions = f"Precautions: {precaution_row.Precaution_1.iloc[0]}, {precaution_row.Precaution_2.iloc[0]}, {precaution_row.Precaution_3.iloc[0]}, {precaution_row.Precaution_4.iloc[0]}"
        else:
            precautions = ""
            
        response_sentence = f"It looks to me like you have {disease}. <br><br> <i>Description: {description}</i><br><br><b>{precautions}</b>"
        
        severity = []
        for each in user_symptoms: 
            sev_row = self.symptom_severity.loc[self.symptom_severity['Symptom'] == each.lower().strip(" ").replace(" ", ""), 'weight']
            if not sev_row.empty:
                severity.append(sev_row.iloc[0])
            
        if severity and (np.mean(severity) > 4 or np.max(severity) > 5):
            response_sentence += "<br><br>Considering your symptoms are severe, and Meddy isn't a real doctor, you should consider talking to one. :)"

        return response_sentence
