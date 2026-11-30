"""
ACH2016 - Inteligência Artificial - MLP
Lucas Puga Agifu - 15639581
Pedro Neves Martins - 14603311
Rafael Vinicius Nunes - 10751960
Yago Bueno Costa - 15526071
"""
import numpy as np
import csv

# =====================================================================
# Leitura de Arquivos
# =====================================================================

def read_csv(filepath="data.csv"):
	data_set = []
	with open(filepath, mode="r", newline="", encoding="utf-8-sig") as file:
		reader = csv.reader(file)
		for row in reader:
			if row:
				data_set.append([float(x) for x in row])
	return np.array(data_set, dtype=np.float64)

def read_txt(filepath="data.txt"):
	data_set = []
	with open(filepath, mode="r", newline="", encoding="utf-8-sig") as file:
		for line in file:
			if line.strip():
				data_set.append([float(x) for x in line.split(",") if x.strip()])
	return np.array(data_set, dtype=np.float64)

def read_npy(filepath="data.npy"):
	return np.load(filepath)