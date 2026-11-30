"""
ACH2016 - Inteligência Artificial - MLP
Lucas Puga Agifu - 15639581
Pedro Neves Martins - 14603311
Rafael Vinicius Nunes - 10751960
Yago Bueno Costa - 15526071
"""
import numpy as np

# =====================================================================
# Implementação do MLP como classe
# =====================================================================
class MLP:
	"""
	Classe contendo todas as propriedades e funções necessárias para funcionamento. Funções de ativação e de perda
	devem ser fornecidas na instanciação do objeto, assim como valores de taxa de aprendizado, decaimento e otimizador.
	Implementação assumindo a existência de uma única camada escondida, conforme enunciado pelo problema.
	"""
	def __init__(self, layers, learning_rate=0.1, f_z=None, f_y=None, f_z_der=None, f_y_der=None,
	             f_loss=None, optimizer='sgd', lr_decay=0.0):
		"""
		Inicialização do MLP. As variáveis de peso são iniciadas com valores aleatórios entre [-1.5, 1.5), as entradas
		de neurônio com espaço reservado em memória e previous_delta com zeros para não impactar na 1a interação de cálculo.
		Valores dos neurônios ativados iniciam com 1 para deixar o neurônio "artifical" de bias pronto para ser usado.

		:param layers: Lista com o número de neurônios por camada. Ex: [120, 60, 26] -> 120 entradas, 60 ocultos, 26 saídas.
		:param f_loss: Função de perda
		:param optimizer: 'sgd' ou 'sgd_decay' (regra delta generalizada padrão ou com queda de coeficiente, padrão='sgd')
		:param lr_decay: Taxa de queda do coeficiente de aprendizado (usado apenas se optimizer='sgd_decay').
		"""
		self.W = [] # Matriz de pesos (cada camada de pesos será uma lista aninhada)
		self.neurons_in = [] # Matriz das entradas dos neurônios (utilizada no backpropagation)
		self.previous_delta = [] # Matriz do delta anterior para gradiente com momentum

		# Inicialização das matrizes
		for i in range(1, len(layers)):
			# Variáveis para o formato de cada camada da rede
			n_neurons = layers[i]
			n_weights = layers[i-1]
			# Formato da camada (nro_neurônios, bias + nro_pesos_neurônio)
			layer_shape = (n_neurons, n_weights + 1)

			# w_0 (bias) + w_1...w_n (pesos) aleatórios no intervalo [-1.5, 1.5) para cada neurônio
			# uso de intervalo relativamente grande para evitar mínimos locais no início da rede
			self.W.append(np.random.uniform(-1.5, 1.5, layer_shape))
			# z_in_1...z_in_j ou y_in_1...y_in_k sem valores inicializados
			self.neurons_in.append(np.empty(layer_shape))
			# dw_0 (delta do bias) + dw_1...n (delta de cada peso) para cada neurônio
			self.previous_delta.append(np.zeros(layer_shape))

		# Inicialização dos sinais como 1 (serão atualizados no feedforward)
		self.x = np.ones(layers[0] + 1) # x_0 representa o neurônio artificial para o bias
		self.z = np.ones(layers[1] + 1) # z_0 representa o neurônio artificial para o bias

		# Função de ativação e sua derivada para a camada escondida
		self.f_z, self.f_z_der = f_z, f_z_der
		# Função de ativação e sua derivada para a camada de saída
		self.f_y, self.f_y_der = f_y, f_y_der

		# Função de custo escolhida
		self.f_loss = f_loss

		# Configurações do otimizador escolhido
		self.optimizer = optimizer
		self.lr_decay = lr_decay # Assume decaimento > 0

		# Coeficiente de aprendizado e variável auxiliar para decaimento do coeficiente
		self.learning_rate = learning_rate
		self.lr_0 = learning_rate  # coeficiente de aprendizado atual (pode decair)

	def feedforward(self, x):
		"""
		Função para cálculo da saída da rede neural para uma entrada de sinais x.

		:param x: Vetor das entradas de sinais (de preferência vetor numpy)
		:return: Vetor das saídas da rede neural (em vetor numpy).
		"""
		# Calcula as entradas e as ativações dos neurônios da camada escondida
		self.x[1:] = x # Copia somente x_1...x_n, pois x_0 é o "neurônio" bias da camada e já iniciado em 1
		# Calcula z_in_j = somatório(x_i * w_i_j, i de 0 até n) para cada neurônio de uma vez por multiplicação matricial
		z_in = np.dot(self.W[0], self.x) # vetor de todos z_in da camada
		self.neurons_in[0] = z_in # Guarda a entrada de todos os neurônios para usar no backpropagation
		z = self.f_z(z_in) # Cálculo da ativação do neurônio conforme a função escolhida (aceita paramêtro de vetor)

		# Calcula entradas e as ativações dos neurônios da camada de saída
		self.z[1:] = z # Copia somente z_1...z_p, pois z_0 é o "neurônio" bias da camada e já iniciado em 1
		# Calcula y_in_k = somatório(z_j * w_j_k, j de 0 até p) para cada neurônio de uma vez por multiplicação matricial
		y_in = np.dot(self.W[1], self.z) # vetor de todos y_in da camada
		self.neurons_in[1] = y_in # Guarda a entrada de todos os neurônios para usar no backpropagation
		y = self.f_y(y_in) # Cálculo da ativação do neurônio conforme a função escolhida (aceita paramêtro de vetor)

		return y

	def backpropagation(self, y, y_target):
		"""
		Calcula os valores de delta_k e delta_j para atualização dos pesos da rede neural por retro propagação.

		:param y: Vetor das saídas da rede neural (de preferência vetor numpy)
		:param y_target: Vetor das labels do conjunto de dados (de preferência vetor numpy)
		:return: Tupla (delta_j, delta_k) para utilizar na atualização de pesos.
		"""
		z_in, y_in = self.neurons_in[0], self.neurons_in[1] # Recupera as entradas calculadas no feedforward
		delta_k = (y_target - y) * self.f_y_der(y_in) # Calcula a informação de erro para cada neurônio (operação vetorial)
		w = self.W[1][:,1:] # Pega os pesos w ignorando w_0, que é o bias
		delta_j = np.dot(delta_k, w) * self.f_z_der(z_in) # Calcula as informações de erro por produto matricial

		return delta_j, delta_k

	def weights_update(self, delta_j, delta_k, momentum_coeff):
		"""
		Utiliza delta_j e delta_k para alterar os pesos da rede neural. Será utilizado gradiente descendente com
		momentum se o coeficiente for fornecido.

		:param delta_j: Vetor dos deltas de cada neurônio da camada escondida (de preferência vetor numpy)
		:param delta_k: Vetor dos deltas de cada neurônio da camada de saída (de preferência vetor numpy)
		:param momentum_coeff: Coeficiente de momento para manutenção da inércia da descida do gradiente
		:return: None.
		"""
		# Conversão de nomes de variável para os cálculos refletirem diretamente o material didático
		learning_rate, x, z, previous_dv, previous_dw = self.learning_rate, self.x, self.z, self.previous_delta[0], self.previous_delta[1]

		# Calcula o delta de todos os pesos, a multiplicação matricial "delta_k * z" retorna a matriz da multiplicação do
		# vetor coluna delta_k pelo vetor linha z transposto, resultando uma matriz "m x p" de "delta_k_i * z_j" para cada par (i, j)
		dw = learning_rate * np.outer(delta_k, z) + momentum_coeff * previous_dw
		self.W[1] += dw # w = w + dw, em operação matricial, ou seja, altera todos os pesos da camada elemento a elemento
		self.previous_delta[1] = dw # Guarda a informação do último dw

		# Calcula o delta de todos os pesos, a multiplicação matricial "delta_j * x" retorna a matriz da multiplicação
		# do vetor coluna delta_j pelo vetor linha x transposto, resultando uma matriz "p x n" de "delta_j_i * x_j" para cada par (i, j)
		dv = learning_rate * np.outer(delta_j, x) + momentum_coeff * previous_dv
		self.W[0] += dv # v = v + dv, em operação matricial, ou seja, altera todos os pesos da camada elemento a elemento
		self.previous_delta[0] = dv # Guarda a informação do último dv

	def update_learning_rate(self, epoch):
		"""
		Atualiza a taxa de aprendizado de acordo com a época atual do treinamento. Só é utilizado se foi escolhido o
		otimizador 'sgd_decay' na inicialização do MLP.

		:param epoch: Época atual (int)
		:return: None.
		"""
		# Regra delta generalizada (não há atualização da taxa de aprendizado)
		if self.optimizer == 'sgd':
			self.learning_rate = self.lr_0

		# Regra delta com decaimento (atualiza conforme n = n_0 / (1 + decaimento * época))
		elif self.optimizer == 'sgd_decay':
			self.learning_rate = self.lr_0 / (1.0 + self.lr_decay * epoch)

	def loss_function(self, x, y):
		"""
		Função de perda do conjunto fornecido. Função utilizada para validação e cálculo da parada antecipada.

		:param x: Vetor de entradas (de preferência vetor numpy)
		:param y: Vetor de labels (de preferência vetor numpy)
		:return: Erro médio da época inteira para os vetores fornecidos.
		"""
		# Guarda o acúmulo de erros e "n" para fazer a média da época
		sum_errs = 0
		n = len(x)
		for i in range(n):
			y_pred = self.feedforward(x[i]) # Prediz y pelo feedforward
			sum_errs = sum_errs + self.f_loss(y[i], y_pred) # Calcula o erro de y em relação ao label
		# Retorna a média dos erros da época
		return sum_errs / n

	def early_stop(self, loss, min_loss, min_state, curr_epoch, patience):
		"""
		Função para verificação da parada antecipada. Ela ocorre se não houver atualização de mínimo dentro do
		intervalo definido pelo parâmetro de paciência.

		:param loss: Perda atual
		:param min_loss: Menor perda desde a última atualização
		:param min_state: Estado dos pesos da rede neural no momento de menor perda
		:param curr_epoch: Tempo atual da parada antecipada
		:param patience: Tempo máximo da parada antecipada
		:return: Tupla com os valores de parada e estado atual (deve_parar, perda_minima, estado_minimo, tempo_atual).
		"""
		# Encontrou um novo mínimo
		if loss < min_loss:
			# Guarda as informações de mínimo
			min_loss = loss
			min_state = (self.W[0].copy(), self.W[1].copy())
			# Retorna informando que ainda não atingiu a parada atencipada e o novo estado de mínimo
			return False, min_loss, min_state, 0

		# Não encontrou um novo mínimo, então acumula mais uma iteração de época dentro da paciência
		curr_epoch += 1
		if curr_epoch >= patience:
			# Ultrapassou o limite de paciênia, atualiza os pesos com o mínimo encontrado anteriormente
			self.W[0], self.W[1] = min_state
			# Retorna informando que deve parar atencipadamente e as informações do estado de parada
			return True, min_loss, min_state, curr_epoch

		# Ainda não atingiu o limite da paciência, então continua acumulando épocas
		return False, min_loss, min_state, curr_epoch

	def train(self, x, y, epochs, validation_set=None, patience=20, momentum_coeff=0.0):
		"""
		Realiza treinamento por amostra do conjunto de dados fornecido. Utiliza momentum e parada antecipada somente se
		fornecidos os parâmetros necessários.

		:param x: Vetor de entradas (de preferência vetor numpy)
		:param y: Vetor de labels (de preferência vetor numpy)
		:param epochs: Por quantas épocas será realizado o treinamento
		:param validation_set: Matriz dos dados de validação ([x_test, y_test], de preferência vetor numpy)
		:param patience: Parâmetro de paciência da parada antecipada (padrão: 20)
		:param momentum_coeff: Coeficiente de momento para a regra delta (padrão: 0)
		:return: None.
		"""
		# Caso o usuário forneça listas ao invés de vetores numpy faz a conversão, caso já seja vetor numpy asarray ignora
		x = np.asarray(x, dtype=np.float64)
		y = np.asarray(y, dtype=np.float64)

		# Somente inicia as variáveis para parada antecipada se houver o conjunto de validação
		if validation_set is not None:
			# Converte para numpy array se já não for
			x_val = np.asarray(validation_set[0], dtype=np.float64)
			y_val = np.asarray(validation_set[1], dtype=np.float64)

			# Inicia os valores de rastreabilidade do melhor estado encontrado
			min_loss = float("inf") # Iniciado como "infinito" para ser obrigatoriamente troca na primeira época
			min_state = (self.W[0].copy(), self.W[1].copy()) # Cria um estado inicial com os pesos iniciais da arquitetura
			epoch = 0

		# Guarda o contador de época em epoch_i para usar no sgd_decay se escolhido
		for epoch_i in range(epochs):
			# Atualizar learning rate conforme o otimizador escolhido ('sgd' não fará nada)
			self.update_learning_rate(epoch_i)

			# Treinamento por amostra
			for i in range(len(x)):
				y_layer = self.feedforward(x[i])
				delta_j, delta_k = self.backpropagation(y_layer, y[i])
				self.weights_update(delta_j, delta_k, momentum_coeff)

			# Se houver conjunto de validação verifica parada antecipada
			if validation_set is not None:
				loss = self.loss_function(x_val, y_val) # Cálculo da função de perda
				# Atualização das variáveis para a parada antecipada
				# (notar que "epoch" se refere à época atual dentro da contagem de paciência, não do treinamento)
				stop, min_loss, min_state, epoch = self.early_stop(
					loss, min_loss, min_state, epoch, patience
				) # Cálculo da condição de parada

				if stop:
					break # Sai do treinamento se atingiu a condição da parada antecipada

	def test(self, x):
		"""
		Cálcula a saída da rede neural para uma amostra ou conjunto de amostras fornecida. Não altera pesos da rede.

		:param x: Amostra ou conjunto de amostras (de preferência vetor numpy)
		:return: Vetor de predição como vetor numpy.
		"""
		# Transforma para vetor numpy caso não seja, se já for ele apenas cria uma referência direta
		x = np.asarray(x, dtype=np.float64)

		# Se for apenas uma amostra calcula y_pred e já retorna direto
		if x.ndim == 1:
			return self.feedforward(x)

		# Calcula o y_pred para cada amostra do conjunto e acumula em uma lista
		y_pred = [self.feedforward(sample) for sample in x]
		return np.asarray(y_pred) # Retorna no formato de vetor numpy


# =====================================================================
# Main - Usado para Teste de Corretude
# =====================================================================

def main():
	"""
	A main() desse arquivo tem o intuito de testar a corretude da implementação com exemplos básicos
	fornecidos na disciplina. Para uma busca de parâmetros mais detalhada implementamos o grid_search.py
	"""
	# Importação de métodos auxiliares para os testes
	from file_loader import read_csv # file_loader.py é arquivo autoral do grupo
	from grid_search import bipolar_sigmoid, bipolar_sigmoid_der, mse # grid_search.py é arquivo autoral do grupo
	# Início da seed para métodos aleatórios
	np.random.seed(42)

	print("======================= Portas Lógicas =======================")

	# ======================= Teste porta AND =======================
	# Leitura dos dados da porta AND
	data = read_csv("data/portas logicas/problemAND.csv")
	# Separação em variáveis
	x, y = data[:, :-1], data[:, -1:]

	# Instância do MLP com uma arquitetura básica para o problema de portas
	mlp = MLP([2, 2, 1],
		learning_rate=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)

	# Treinamento e teste
	mlp.train(x, y, epochs=2000, momentum_coeff=0.8)
	predicted = mlp.test(x)

	# Separação dos dados previstos nas classes -1 (y <= -0.8), 1 (y >= 0.8) e 0 (-0.8 < y < 0.8)
	predicted_classes = np.where(predicted <= -0.8, -1, np.where(predicted >= 0.8, 1, 0))
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == y)
	accuracy = correct / len(y) * 100.0
	print(f"AND: {correct}/{len(y)} amostras corretas ({accuracy:.1f}%)")


	# ======================= Teste porta OR =======================
	# Leitura dos dados da porta OR
	data = read_csv("data/portas logicas/problemOR.csv")
	# Separação em variáveis
	x, y = data[:, :-1], data[:, -1:]

	# Instância do MLP com uma arquitetura básica para o problema de portas
	mlp = MLP([2, 2, 1],
		learning_rate=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)

	# Treinamento e teste
	mlp.train(x, y, epochs=2000, momentum_coeff=0.8)
	predicted = mlp.test(x)

	# Separação dos dados previstos nas classes -1 (y <= -0.8), 1 (y >= 0.8) e 0 (-0.8 < y < 0.8)
	predicted_classes = np.where(predicted <= -0.8, -1, np.where(predicted >= 0.8, 1, 0))
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == y)
	accuracy = correct / len(y) * 100.0
	print(f"OR: {correct}/{len(y)} amostras corretas ({accuracy:.1f}%)")


	# ======================= Teste porta XOR =======================
	# Leitura dos dados da porta XOR
	data = read_csv("data/portas logicas/problemXOR.csv")
	# Separação em variáveis
	x, y = data[:, :-1], data[:, -1:]

	# Instância do MLP com uma arquitetura básica para o problema de portas
	mlp = MLP([2, 2, 1],
		learning_rate=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)

	# Treinamento e teste
	mlp.train(x, y, epochs=2000, momentum_coeff=0.8)
	predicted = mlp.test(x)

	# Separação dos dados previstos nas classes -1 (y <= -0.8), 1 (y >= 0.8) e 0 (-0.8 < y < 0.8)
	predicted_classes = np.where(predicted <= -0.8, -1, np.where(predicted >= 0.8, 1, 0))
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == y)
	accuracy = correct / len(y) * 100.0
	print(f"XOR: {correct}/{len(y)} amostras corretas ({accuracy:.1f}%)")


	print("\n======================= Fausett =======================")
	# ======================= Teste Fausett limpo =======================
	# Leitura dos dados de caracteres do Fausett (versão limpa)
	data = read_csv("data/caracteres-Fausett/caracteres-limpo.csv")
	# Embaralhamento dos dados para retirar o viés de ordem
	np.random.shuffle(data)

	# Separação em variáveis
	x, y = data[:, :-7], data[:, -7:]
	# Separação 2/3 e 1/3 para treinamento e teste, respectivamente
	split_idx = int(2 / 3 * len(x))
	x_train, y_train = x[:split_idx], y[:split_idx]
	x_test, y_test = x[split_idx:], y[split_idx:]

	# Instância do MLP com uma arquitetura que pensamos para o problema de caracteres
	mlp = MLP([63, 50, 7],
		learning_rate=0.01,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der,
		f_loss=mse
	)

	# Treinamento e teste. "Simulação" básica de holdout para corretude
	mlp.train(x_train, y_train, validation_set=[x_test, y_test], epochs=2000, momentum_coeff=0.8)
	predicted = mlp.test(x_test)

	# Transformação das saídas em classes para comparação. Função de decisão: valor máximo
	predicted_classes = np.argmax(predicted, axis=1)
	actual_classes = np.argmax(y_test, axis=1)
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == actual_classes)
	accuracy = correct / len(y_test) * 100.0
	print(f"Fausett limpo: {correct}/{len(y_test)} amostras corretas ({accuracy:.1f}%)")


	# ======================= Teste Fausett ruído =======================
	# Leitura dos dados de caracteres do Fausett (versão com ruído)
	data = read_csv("data/caracteres-Fausett/caracteres-ruido.csv")
	# Embaralhamento dos dados para retirar o viés de ordem
	np.random.shuffle(data)

	# Instância do MLP com uma arquitetura que pensamos para o problema de caracteres
	mlp = MLP([63, 50, 7],
		learning_rate=0.01,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der,
		f_loss=mse
	)

	# Separação em variáveis
	x, y = data[:, :-7], data[:, -7:]
	# Separação 2/3 e 1/3 para treinamento e teste, respectivamente
	split_idx = int(2 / 3 * len(x))
	x_train, y_train = x[:split_idx], y[:split_idx]
	x_test, y_test = x[split_idx:], y[split_idx:]

	# Treinamento e teste. "Simulação" básica de holdout para corretude
	mlp.train(x_train, y_train, validation_set=[x_test, y_test], epochs=2000, momentum_coeff=0.3)
	predicted = mlp.test(x_test)

	# Transformação das saídas em classes para comparação. Função de decisão: valor máximo
	predicted_classes = np.argmax(predicted, axis=1)
	actual_classes = np.argmax(y_test, axis=1)
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == actual_classes)
	accuracy = correct / len(y_test) * 100.0
	print(f"Fausett ruído: {correct}/{len(y_test)} amostras corretas ({accuracy:.1f}%)")

	# ======================= Teste Fausett ruído 20% =======================
	# Leitura dos dados de caracteres do Fausett (versão com ruído 20%)
	data = read_csv("data/caracteres-Fausett/caracteres_ruido20.csv")
	# Embaralhamento dos dados para retirar o viés de ordem
	np.random.shuffle(data)

	# Instância do MLP com uma arquitetura que pensamos para o problema de caracteres
	mlp = MLP([63, 50, 7],
		learning_rate=0.01,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der,
		f_loss=mse
	)

	# Separação em variáveis
	x, y = data[:, :-7], data[:, -7:]
	# Separação 2/3 e 1/3 para treinamento e teste, respectivamente
	split_idx = int(2 / 3 * len(x))
	x_train, y_train = x[:split_idx], y[:split_idx]
	x_test, y_test = x[split_idx:], y[split_idx:]

	# Treinamento e teste. "Simulação" básica de holdout para corretude
	mlp.train(x_train, y_train, validation_set=[x_test, y_test], epochs=2000, momentum_coeff=0.8)
	predicted = mlp.test(x_test)

	# Transformação das saídas em classes para comparação. Função de decisão: valor máximo
	predicted_classes = np.argmax(predicted, axis=1)
	actual_classes = np.argmax(y_test, axis=1)
	# Contagem de acertos e cálculo da acurácia
	correct = np.count_nonzero(predicted_classes == actual_classes)
	accuracy = correct / len(y_test) * 100.0
	print(f"Fausett ruido 20%: {correct}/{len(y_test)} amostras corretas ({accuracy:.1f}%)")


if __name__ == "__main__":
	main()
