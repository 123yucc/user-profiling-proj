import numpy as np
import copy

class GeneticFusionOptimizer:
    def __init__(self, pop_size=50, generations=20, mutation_rate=0.1):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        
    def fitness_func(self, weights, preds_list, y_true):
        """
        计算权重的适应度 (这里使用 -MAE，因为GA通常求最大值)
        weights: [w1, w2, w3]
        preds_list: [pred_text, pred_net, pred_time]
        """
        # 归一化权重，确保和为1
        w = np.array(weights)
        w = w / (np.sum(w) + 1e-9) 
        
        # 加权融合
        final_pred = (w[0] * preds_list[0] + 
                      w[1] * preds_list[1] + 
                      w[2] * preds_list[2])
        
        # 计算MAE
        mae = np.mean(np.abs(final_pred - y_true))
        return -mae # 负的MAE越大越好

    def optimize(self, preds_text, preds_net, preds_time, y_true):
        """
        主函数：运行GA寻找最佳权重
        """
        preds_list = [preds_text, preds_net, preds_time]
        n_weights = 3
        
        # 1. 初始化种群 (随机权重)
        population = np.random.rand(self.pop_size, n_weights)
        
        best_fitness = -float('inf')
        best_weights = None
        
        for gen in range(self.generations):
            fitness_scores = []
            
            # 2. 计算适应度
            for ind in population:
                fit = self.fitness_func(ind, preds_list, y_true)
                fitness_scores.append(fit)
                
                if fit > best_fitness:
                    best_fitness = fit
                    best_weights = ind / np.sum(ind) # 记录归一化后的权重
            
            # 3. 选择 (锦标赛选择或轮盘赌，这里用简单的保留Top-K)
            sorted_idx = np.argsort(fitness_scores)[::-1] # 从大到小
            top_k = population[sorted_idx[:self.pop_size // 2]] # 保留一半
            
            # 4. 交叉 (Crossover)
            offspring = []
            while len(offspring) < self.pop_size - len(top_k):
                p1, p2 = top_k[np.random.choice(len(top_k), 2, replace=False)]
                # 简单的线性交叉
                alpha = np.random.rand()
                child = alpha * p1 + (1 - alpha) * p2
                offspring.append(child)
            
            new_pop = np.vstack((top_k, np.array(offspring)))
            
            # 5. 变异 (Mutation)
            mask = np.random.rand(*new_pop.shape) < self.mutation_rate
            mutation = np.random.randn(*new_pop.shape) * 0.1 # 加上小扰动
            new_pop[mask] += mutation[mask]
            
            population = np.abs(new_pop) # 确保权重非负
            
        return best_weights, -best_fitness # 返回最佳权重和对应的MAE