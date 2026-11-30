"""
ACH2016 - Inteligência Artificial - MLP
Lucas Puga Agifu - 15639581
Pedro Neves Martins - 14603311
Rafael Vinicius Nunes - 10751960
Yago Bueno Costa - 15526071
"""
import time
import numpy as np

# =====================================================================
# Funções de Perda
# =====================================================================

def mse(y_target, y_pred):
	""" MSE (Erro Quadrático Médio) Loss: L = 0.5 * média((y_target - y_pred)^2)"""
	return 0.5 * np.mean((y_target - y_pred) ** 2)

def mae(y_target, y_pred):
	"""MAE (Erro Absoluto Médio) Loss: L = média(|y_target - y_pred|)"""
	return np.mean(np.abs(y_target - y_pred))


# =====================================================================
# Funções de Ativação e Derivadas Vetorizadas
# =====================================================================

# Função sigmóide bipolar e sua derivada
def bipolar_sigmoid(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	return np.tanh(0.5 * np.clip(x, -500.0, 500.0))

def bipolar_sigmoid_der(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	f = np.tanh(0.5 * np.clip(x, -500.0, 500.0))
	return 0.5 * (1.0 - f * f)

# Função ReLU e sua derivada
def relu(x):
	# Utiliza implementação do numpy para pegar o valor máximo
	return np.maximum(0.0, x)

def relu_der(x):
	# relu' tem a característica de ser 1 para x>=0, quando converte a expressão para float True se torna 1 e false 0
	return (x >= 0.0).astype(np.float64)

# Função softsign e sua derivada
def softsign(x):
	return x / (1.0 + np.abs(x))

def softsign_der(x):
	denominator = 1.0 + np.abs(x)
	return 1.0 / (denominator * denominator)

# Função swish e sua derivada
def swish(x):
	# np.clip cria um intervalo para evitar overflow
	x_clip = np.clip(x, -500.0, 500.0)
	sigma = 1.0 / (1.0 + np.exp(-x_clip))
	return x * sigma

def swish_der(x):
	# np.clip cria um intervalo para evitar overflow
	x_clip = np.clip(x, -500.0, 500.0)
	sigma = 1.0 / (1.0 + np.exp(-x_clip))
	f = x * sigma
	return f + sigma * (1.0 - f)

# Função tangente hiperbólica e sua derivada
def tanh(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	return np.tanh(np.clip(x, -500.0, 500.0))

def tanh_der(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	f = np.tanh(np.clip(x, -500.0, 500.0))
	return 1.0 - f * f

# Função Tanh Shrink e sua derivada
def tanh_shrink(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	return x - np.tanh(np.clip(x, -500.0, 500.0))

def tanh_shrink_der(x):
	# Utiliza a implementação do numpy para tanh e np.clip cria um intervalo para evitar overflow
	f = np.tanh(np.clip(x, -500.0, 500.0))
	return f * f


# =====================================================================
# Hold-out e Validação Cruzada
# =====================================================================

def split_train_test(x, y, train_ratio=0.7):
	"""
	Divide o conjunto x e y em conjuntos de treino e teste. A divisão é feita sem embaralhamento e na proporção
	estabelecida no parâmetro da função. A proporção de dados de teste é dado por (1 - train_ratio).

	:param x: Vetor de entradas (de preferência vetor numpy)
	:param y: Vetor de labels (de preferência vetor numpy)
	:param train_ratio: Proporção dos dados que devem ser separados por treinamento (padrão: 0.7)
	:return: Tupla com os conjuntos de treino e teste divididos (x_train, y_train, x_test, y_test).
	"""
	# Caso o usuário forneça listas ao invés de vetores numpy faz a conversão
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)

	# Encontra o índice que divide o conjunto na proporção treino e teste
	n_train = int(len(x) * train_ratio)

	# Separa os conjuntos de treino
	x_train = x[:n_train]
	y_train = y[:n_train]

	# Separa os conjuntos de teste
	x_test = x[n_train:]
	y_test = y[n_train:]

	return x_train, y_train, x_test, y_test


def cross_validate(model, x, y, k=5, epochs=100, patience=20, momentum_coeff=0.0):
	"""
	Treina uma cópia independente do modelo MLP para cada dobra do conjunto de dados e retorna seus resultados. A cada
	fold o modelo é reiniciado ao seu estado inicia da validação cruzada.

	:param model: Instância do modelo MLP a fazer a validação cruzada
	:param x: Vetor de entradas embaralhado (de preferência vetor numpy)
	:param y: Vetor de labels embaralhado (de preferência vetor numpy)
	:param k: Quantidade de dobras a serem utilizadas na validação cruzada (padrão: 5)
	:param epochs: Quantidade de épocas em cada treino (padrão: 100)
	:param patience: Parâmetro de paciência para a parada antecipada no treinamento (padrão: 20)
	:param momentum_coeff: Coeficiente de momento para a regra delta (padrão: 0)
	:return: Lista de tupla contendo as informaçẽoes de dobras, acurácia, perda e tempo de treino para cada dobra.
	"""
	# Biblioteca auxiliar para fazer cópias do modelo e manter o original inalterado
	import copy

	# Caso o usuário forneça listas ao invés de vetores numpy faz a conversão
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)

	results = []
	# Gera um vetor dos indices do conjunto ([0, 1, 2...n-1, n])
	indices = np.arange(len(x))
	# Reparte os indices em k dobras
	folds = np.array_split(indices, k)
	fold = 0
	# Itera os indices das dobras
	for fold_idx in folds:
		# Reinicia o modelo para sua arquitetura inicial fazendo uma cópia do modelo base
		fold_model = copy.deepcopy(model)

		# Remove os indices da dobra do vetor dos indices de treino
		train_idx = np.delete(indices, fold_idx)
		# Reparte os vetores de treino a partir dos indices de treino
		x_train, y_train = x[train_idx], y[train_idx]
		# Reparte os vetores de validação a partir dos indices da dobra atual
		x_val, y_val = x[fold_idx], y[fold_idx]

		# Guarda a duração do treinamento de cada dobre para comparação
		start = time.perf_counter()
		fold_model.train(x_train, y_train, epochs=epochs,
						 validation_set=[x_val, y_val], patience=patience,
						 momentum_coeff=momentum_coeff)
		train_time = time.perf_counter() - start

		# Guarda o resultado da dobra atual em uma lista para comparar ao final
		fold += 1
		results.append({
			'fold': fold,
			'accuracy': accuracy(fold_model, x_val, y_val),
			'loss': fold_model.loss_function(x_val, y_val),
			'train_time': train_time
		})

	# Retorna a lista para ser analisada na main()
	return results


def accuracy(model, x, y):
	"""
	Calcula a acurácia de um modelo MLP para um conjunto de dados de entradas e saídas.

	:param model: Instância do modelo MLP a fazer o cálculo de acurácia com o conjunto de dados
	:param x: Vetor de entradas (de preferência vetor numpy)
	:param y: Vetor de labels (de preferência vetor numpy)
	:return: As acurácias para cada amostra no conjunto de entradas comparado com as suas labels.
	"""
	# Caso o usuário forneça listas ao invés de vetores numpy faz a conversão
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)

	# Acumula os valores preditos para cada amostra no conjunto
	predictions = np.asarray([model.feedforward(sample) for sample in x])
	# Calcula os acertos de acordo com o valor esperado y. Função de decisão: valor máximo
	corrects = np.argmax(predictions, axis=1) == np.argmax(y, axis=1)
	# Retorna a média de acertos em porcentagem
	return np.mean(corrects) * 100.0


def aggregate_cv_results(fold_results):
	"""
	Agrega as informações da lista de resultados da validação cruzada em um dicionário plano contendo informações de
	médias, desvios padrões e o tempo total de treino da validação cruzada.

	:param fold_results: Lista de tuplas com as informações de uma validação cruzada com k folds.
	:return: Dicionário de médias, desvio padrões e acúmulo da acurácia, perda e tempo de treino.
	"""
	# Acumula todas as acurácias de perdas das dobras em um vetor único
	accuracies = np.asarray([result['accuracy'] for result in fold_results])
	losses = np.asarray([result['loss'] for result in fold_results])

	# Agrega as informações em média, desvio padrão e soma dos resultados
	return {
		'accuracy_val': float(np.mean(accuracies)),
		'accuracy_std': float(np.std(accuracies)),
		'loss': float(np.mean(losses)),
		'loss_std': float(np.std(losses)),
		'train_time': float(sum(result['train_time'] for result in fold_results))
	}

def main():
	"""
	A main() desse arquivo é responsável por achar os hiper parâmetros ótimos para a arquitetura da MLP para o problema
	de classificação de caracteres. Utiliza validação cruzada e grid search amplo para fazer a busca de parâmetros.
	"""
	# Importação da classe MLP e métodos auxiliares de leitura de arquivo
	from mlp_numpy import MLP # mlp_numpy.py é arquivo autoral do grupo
	from file_loader import read_npy # file_loader.py é arquivo autoral do grupo

	# Carrega o conjunto de dados dos caracteres completos
	x_comp = read_npy("data/CARACTERES COMPLETO/X.npy")
	y_comp = read_npy("data/CARACTERES COMPLETO/Y_classe.npy")

	# O arquivo original é uma matriz 4-dimensional (1326, 10, 12, 1), o reshape transforma em (1326, 120), isso é
	# 1326 linhas de 120 entradas cada
	x_comp = x_comp.reshape(len(x_comp), -1)

	# Ignora os últimos 130 exemplos como requisitado no enunciado
	x = x_comp[:-130]
	y = y_comp[:-130]

	# Guarda os exemplos reservados para serem incorporados no teste final da rede neural
	x_reserved = x_comp[-130:]
	y_reserved = y_comp[-130:]

	# Embaralha o conjunto x
	np.random.seed(42)
	np.random.shuffle(x)

	# Embaralha o conjunto y
	np.random.seed(42) # Ao utilizar a mesma seed a máquina aleatória reinicia e embaralha na mesma ordem de x
	np.random.shuffle(y)

	# Junta de volta os dados reservados
	x = np.concatenate((x, x_reserved), axis=0)
	y = np.concatenate((y, y_reserved), axis=0)

	# Faz o split na proporção 2/3 para treino e 1/3 para teste (que compreendem os 130 reservados)
	x_train, y_train, x_test, y_test = split_train_test(x, y, 2/3)

	# Exibição de informações do conjunto e validação cruzada
	k_folds = 5
	print(f"Dados: {len(x)} amostras, {x.shape[1]} entradas, {y.shape[1]} saídas")
	print(f"Validação cruzada: {k_folds} folds")

	# Define parâmetros iniciais para a arquitetura
	default = {
		"in_neurons": 120,
		"hidden_neurons": 60,
		"out_neurons": 26,
		"f_z": bipolar_sigmoid,
		"f_z_der": bipolar_sigmoid_der,
		"f_y": bipolar_sigmoid,
		"f_y_der": bipolar_sigmoid_der,
		"f_loss": mse,
		"epochs": 100,
		"patience": 20,
	}


	print("\n============================================================")
	print("FASE 1: Grid Search - Learning Rate x Momentum")
	print("============================================================")

	# Definição dos parâmetros que serão testados na validação cruzada
	learning_rates = [0.5, 0.1, 0.05, 0.01, 0.005, 0.001]
	momentum_coeffs = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]

	# Lista para acumular os resultados para serem ranqueados posteriormente
	results_fase1 = []
	# Itera as possíveis combinações
	for lr in learning_rates:
		for mc in momentum_coeffs:
			# Inicia uma arquitetura de MLP com valores default e taxa de aprendizado atual
			mlp = MLP([default['in_neurons'], default['hidden_neurons'], default['out_neurons']],
				learning_rate=lr,
				f_z=default['f_z'], f_y=default['f_y'],
				f_z_der=default['f_z_der'], f_y_der=default['f_y_der'],
				f_loss=default['f_loss'],
			)

			# Treina e avalia a combinação de taxa de aprendizado e momentum atuais
			cv_results = cross_validate(
				mlp, x_train, y_train, k=k_folds, epochs=default['epochs'],
				patience=default['patience'], momentum_coeff=mc
			)

			# Tira as médias e desvios padrões dos resultados da validação cruzada
			metrics = aggregate_cv_results(cv_results)
			metrics['params'] = {'learning_rate': lr, 'momentum': mc}

			# Guarda e exibe os resultados da combinação atual
			results_fase1.append(metrics)
			print(f"  LR={lr:.3f}, Mom={mc:.2f} -> CV: "
				  f"{metrics['accuracy_val']:.1f}% ± {metrics['accuracy_std']:.1f}% "
				  f"({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase1.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe os 5 melhores resultados de combinações
	print(f"\n>>> Top 5 da Fase 1:")
	for i, r in enumerate(results_fase1[:5]):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("FASE 2: Grid Search - Tamanho da Camada Escondida")
	print("============================================================")

	# Usa a melhor taxa de aprendizado e momentum encontrados anteriormente
	best_lr = results_fase1[0]['params']['learning_rate']
	best_momentum = results_fase1[0]['params']['momentum']
	print(f"Usando LR={best_lr}, Momentum={best_momentum} (melhores da Fase 1)\n")

	# Valores do tamanho da camada escondida que serão avaliados
	hidden_layer_sizes = [20, 30, 40, 50, 60, 70, 80, 90, 100]

	# Lista dos resultados para comparação
	results_fase2 = []
	for hidden_size in hidden_layer_sizes:
		# Cria uma arquitetura nova de MLP para cada tamanho de camada escondida usando a melhor taxa de aprendizado
		mlp = MLP([default['in_neurons'], hidden_size, default['out_neurons']],
			learning_rate=best_lr,
			f_z=default['f_z'], f_y=default['f_y'],
			f_z_der=default['f_z_der'], f_y_der=default['f_y_der'],
			f_loss=default['f_loss'],
		)

		# Treina e avalia o tamanho de camada escondida atual
		cv_results = cross_validate(
			mlp, x_train, y_train, k=k_folds, epochs=default['epochs'],
			patience=default['patience'], momentum_coeff=best_momentum
		)

		# Tira as médias e desvios padrões dos resultados da validação cruzada
		metrics = aggregate_cv_results(cv_results)
		metrics['params'] = {'hidden_size': hidden_size, 'learning_rate': best_lr, 'momentum': best_momentum}

		# Guarda e exibe os resultados da combinação atual
		results_fase2.append(metrics)
		print(f"  Hidden={hidden_size:3d} -> CV: {metrics['accuracy_val']:.1f}% ± "
			  f"{metrics['accuracy_std']:.1f}% ({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase2.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe os 5 melhores resultados de combinações
	print(f"\n>>> Top 5 da Fase 2:")
	for i, r in enumerate(results_fase2[:5]):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("FASE 3: Grid Search - Funções de Ativação")
	print("============================================================")

	# Usa a melhor quantidade de neurônio da camada escondida testada anteriormente
	best_hidden = results_fase2[0]['params']['hidden_size']
	print(f"Usando Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")

	# Dicionário para facilitar a iteração das funções
	functions = {
		"bipolar_sigmoid": (bipolar_sigmoid, bipolar_sigmoid_der),
		"relu": (relu, relu_der),
		"softsign": (softsign, softsign_der),
		"swish": (swish, swish_der),
		"tanh": (tanh, tanh_der),
		"tanh_shrink": (tanh_shrink, tanh_shrink_der),
	}

	# Lista para guardar e comparar os resultados das combinações de funções
	results_fase3 = []
	# Itera todas as combinações possíveis de f_z, f_y e suas derivadas
	for y_name, (f_y, f_y_der) in functions.items():
		for z_name, (f_z, f_z_der) in functions.items():
			# Cria uma nova MLP com os melhores valores atuais e a combinação de funções
			mlp = MLP([default['in_neurons'], best_hidden, default['out_neurons']],
				learning_rate=best_lr,
				f_z=f_z, f_y=f_y,
				f_z_der=f_z_der, f_y_der=f_y_der,
				f_loss=default['f_loss'],
			)

			# Treina e avalia a combinação de funções para f_z e f_y atual
			cv_results = cross_validate(
				mlp, x_train, y_train, k=k_folds, epochs=default['epochs'],
				patience=default['patience'], momentum_coeff=best_momentum
			)

			# Tira as médias e desvios padrões dos resultados da validação cruzada
			metrics = aggregate_cv_results(cv_results)
			metrics['params'] = {'f_z': z_name, 'f_y': y_name, 'hidden_size': best_hidden,
					  'learning_rate': best_lr, 'momentum': best_momentum}

			# Guarda e exibe os resultados da combinação atual
			results_fase3.append(metrics)
			print(f"  f_z:{z_name:20s}, f_y:{y_name:20s} -> CV: {metrics['accuracy_val']:.1f}% ± "
				  f"{metrics['accuracy_std']:.1f}% ({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase3.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe os 5 melhores resultados de combinações
	print(f"\n>>> Top 5 da Fase 3:")
	for i, r in enumerate(results_fase3[:5]):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("FASE 4: Grid Search - Funções de Perda")
	print("============================================================")

	# Usa a melhor combinação de funções de ativação da lista
	f_z_name = results_fase3[0]['params']['f_z']
	f_y_name = results_fase3[0]['params']['f_y']
	# Pega as funções de ativação através do dicionário
	best_f_z, best_f_z_der = functions.get(f_z_name)
	best_f_y, best_f_y_der = functions.get(f_y_name)
	print(f"Usando f_z={f_z_name}, f_y={f_y_name}, Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")

	# Possíveis funções de perda a serem utilizadas
	f_losses = [("MSE", mse), ("MAE", mae)]

	# Lista para guardar os resultados para comparar futuramente
	results_fase4 = []
	for name, f_loss in f_losses:
		# Cria uma nova MLP com os melhores valores atuais e a função de perda atual
		mlp = MLP([default['in_neurons'], best_hidden, default['out_neurons']],
			learning_rate=best_lr,
			f_z=best_f_z, f_y=best_f_y,
			f_z_der=best_f_z_der, f_y_der=best_f_y_der,
			f_loss=f_loss
		)

		# Treina e avalia a função de perda atual
		cv_results = cross_validate(
			mlp, x_train, y_train, k=k_folds, epochs=default['epochs'],
			patience=default['patience'], momentum_coeff=best_momentum
		)

		# Tira as médias e desvios padrões dos resultados da validação cruzada
		metrics = aggregate_cv_results(cv_results)
		metrics['params'] = {'f_loss': name, 'f_z': f_z_name, 'f_y': f_y_name, 'hidden_size': best_hidden,
			      'learning_rate': best_lr, 'momentum': best_momentum}

		# Guarda e exibe os resultados da combinação atual
		results_fase4.append(metrics)
		print(f"  {name:20s} -> CV: {metrics['accuracy_val']:.1f}% ± "
			  f"{metrics['accuracy_std']:.1f}% ({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase4.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe o resultado de cada função de perda
	print(f"\n>>> Ranking da Fase 4:")
	for i, r in enumerate(results_fase4):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("FASE 5: Grid Search - Épocas x Paciência")
	print("============================================================")

	# Usa a melhor função de perda da lista
	best_loss_name = results_fase4[0]['params']['f_loss']
	best_f_loss = mse if best_loss_name == 'MSE' else mae
	print(f"Usando f_loss={best_loss_name}, f_z={f_z_name}, f_y={f_y_name}, Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")

	# Definição dos parâmetros que serão testados na validação cruzada
	epochs = [100, 200, 500, 1000]
	patiences = [10, 20, 50, 100]
	# Lista para guardar e comparar os resultados das combinações de épocas e paciência
	results_fase5 = []
	# Itera todas as combinações de épocas e paciência das listas
	for epochs in epochs:
		for patience in patiences:
			# Cria uma nova MLP com os melhores valores atuais
			mlp = MLP([default['in_neurons'], best_hidden, default['out_neurons']],
				learning_rate=best_lr,
				f_z=best_f_z, f_y=best_f_y,
				f_z_der=best_f_z_der, f_y_der=best_f_y_der,
				f_loss=best_f_loss
			)

			# Treina e avalia a combinação de época e paciência atual
			cv_results = cross_validate(
				mlp, x_train, y_train, k=k_folds, epochs=epochs,
				patience=patience, momentum_coeff=best_momentum
			)

			# Tira as médias e desvios padrões dos resultados da validação cruzada
			metrics = aggregate_cv_results(cv_results)
			metrics['params'] = {'epochs': epochs, 'patience': patience, 'f_loss': best_loss_name, 'f_z': f_z_name,
				'f_y': f_y_name, 'hidden_size': best_hidden, 'learning_rate': best_lr, 'momentum': best_momentum}

			# Guarda e exibe os resultados da combinação atual
			results_fase5.append(metrics)
			print(f"  Epochs={epochs:4d}, Patience={patience:2d} -> CV: "
				  f"{metrics['accuracy_val']:.1f}% ± {metrics['accuracy_std']:.1f}% "
				  f"({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase5.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe os 5 melhores resultados de combinações
	print(f"\n>>> Top 5 da Fase 5:")
	for i, r in enumerate(results_fase5[:5]):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("FASE 6: SGD com Decay")
	print("============================================================")

	# Usa a melhor combinação de épocas e paciência da lista
	best_epochs = results_fase5[0]['params']['epochs']
	best_patience = results_fase5[0]['params']['patience']

	# Valores de decaimento a serem analisados para o gradiente descente com decaimento
	decays = [0.001, 0.005, 0.01, 0.05, 0.1]

	# Lista para guardar e comparar os resultados de decaimento
	results_fase6 = []
	for lr_decay in decays:
		# Cria uma nova MLP com os melhores valores e o decaimento atuais
		mlp = MLP([default['in_neurons'], best_hidden, default['out_neurons']],
			learning_rate=best_lr, optimizer='sgd_decay', lr_decay=lr_decay,
			f_z=best_f_z, f_y=best_f_y,
			f_z_der=best_f_z_der, f_y_der=best_f_y_der,
			f_loss=best_f_loss
		)

		# Treina e avalia o decaimento atual
		cv_results = cross_validate(
			mlp, x_train, y_train, k=k_folds, epochs=best_epochs,
			patience=best_patience, momentum_coeff=best_momentum
		)

		# Tira as médias e desvios padrões dos resultados da validação cruzada
		metrics = aggregate_cv_results(cv_results)
		metrics['params'] = {'lr_decay': lr_decay, 'optimizer': 'sgd_decay', 'epochs': best_epochs,
			'patience': best_patience}

		# Guarda e exibe os resultados da combinação atual
		results_fase6.append(metrics)
		print(f"  Decay={lr_decay:.3f} -> CV: {metrics['accuracy_val']:.1f}% ± "
			  f"{metrics['accuracy_std']:.1f}% ({metrics['train_time']:.1f}s)")

	# Ordena os resultados por acurácia decrescente
	results_fase6.sort(key=lambda r: r['accuracy_val'], reverse=True)
	# Exibe os 5 melhores resultados de decaimento
	print(f"\n>>> Top 5 da Fase 6:")
	for i, r in enumerate(results_fase6[:5]):
		print(f"  {i+1}. {r['params']} -> CV: {r['accuracy_val']:.1f}% ± {r['accuracy_std']:.1f}%")


	print("\n============================================================")
	print("RESUMO FINAL - Melhores Configurações por Fase")
	print("============================================================")

	# Melhores resultados de cada fase
	all_best = [
		("LR x Momentum", results_fase1[0]),
		("Hidden Size", results_fase2[0]),
		("Ativação", results_fase3[0]),
		("Perda", results_fase4[0]),
		("Épocas x Paciência", results_fase5[0]),
		("SGD Decay", results_fase6[0]),
	]

	# Exibe as métricas do melhor de cada fase
	for phase, result in all_best:
		print(f"\n{phase}:")
		print(f"  Parâmetros: {result['params']}")
		print(f"  Acurácia CV: {result['accuracy_val']:.1f}% ± {result['accuracy_std']:.1f}%")
		print(f"  Tempo: {result['train_time']:.1f}s")

	# Encontrar a melhor configuração geral pela acurácia média
	all_results = results_fase1 + results_fase2 + results_fase3 + results_fase4 + results_fase5 + results_fase6
	all_results.sort(key=lambda r: r['accuracy_val'], reverse=True)

	print("\n============================================================")
	print("MELHOR CONFIGURAÇÃO ABSOLUTA (por acurácia média de CV):")
	print("============================================================")
	print(f"  Parâmetros: {all_results[0]['params']}")
	print(f"  Acurácia CV: {all_results[0]['accuracy_val']:.1f}% ± {all_results[0]['accuracy_std']:.1f}%")
	print(f"  Tempo: {all_results[0]['train_time']:.1f}s")

	# Exibe as 10 melhores configurações por acurácia média
	print("\nTop 10 configurações por acurácia média de CV:")
	for i, r in enumerate(all_results[:10]):
		print(f"  {i+1:2d}. CV: {r['accuracy_val']:5.1f}% ± {r['accuracy_std']:.1f}% | {r['params']}")


	print("\n============================================================")
	print("AVALIAÇÃO FINAL DO MODELO NO CONJUNTO DE TESTE")
	print("============================================================")

	# Usa o melhor decaimento calculado
	best_decay = results_fase6[0]["params"]["lr_decay"]

	# Verifica se é melhor utilizar ou não o decaimento da taxa de aprendizado
	better_without_decay = results_fase5[0]['params']['accuracy_val'] > results_fase6[0]['params']['accuracy_val']
	otimizador = 'sgd' if better_without_decay else 'sgd_decay'

	# Construção da arquitetura final com os hiper parâmetros com melhores resultados
	final_mlp = MLP(
		[default['in_neurons'], best_hidden, default['out_neurons']],
		learning_rate=best_lr,
		optimizer=otimizador,
		lr_decay=best_decay,
		f_z=best_f_z, f_y=best_f_y,
		f_z_der=best_f_z_der, f_y_der=best_f_y_der,
		f_loss=best_f_loss
	)

	# Treino do modelo final
	final_mlp.train(x_train, y_train, validation_set=[x_test, y_test],
		epochs=best_epochs, patience=best_patience, momentum_coeff=best_momentum)

	# Medição da acurácia no conjunto de teste isolado
	test_acc = accuracy(final_mlp, x_test, y_test)
	test_loss = final_mlp.loss_function(x_test, y_test)

	print(f"Acurácia Final: {test_acc:.2f}%")
	print(f"Loss Final: {test_loss:.4f}")


if __name__ == "__main__":
	main()
