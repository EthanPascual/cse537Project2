# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """

    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFoods = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        score = successorGameState.getScore()

        foodPositions = newFoods.asList()
        FOOD_WEIGHT = 2 # weighting food ? 
        POWER_WEIGHT = 5 # we must eat the ghost!
        if len(foodPositions) > 0:
            closestFoodDistance = min([manhattanDistance(newPos, foodPos) for foodPos in foodPositions])
            score += FOOD_WEIGHT * (1 / closestFoodDistance) 

        if len(newGhostStates) > 0:
            ghostPositions = [ghost.getPosition() for ghost in newGhostStates]
            minGhostDistance = min([manhattanDistance(newPos, ghostPos) for ghostPos in ghostPositions])

            if max(newScaredTimes) == 0 and minGhostDistance <= 2:
                score -= 500
            else:
                score += POWER_WEIGHT * sum(newScaredTimes)

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        def minimaxhelper(state, agentIndex, depth):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state), None
            if agentIndex == 0:
                return maxValue(state, agentIndex, depth)
            else:
                return minValue(state, agentIndex, depth)

        
        def maxValue(state: GameState, agentIndex, depth):
            bestValue = float("-inf")
            move = None
            actions = state.getLegalActions(0)
            if not actions:
                return self.evaluationFunction(state), None
            for action in actions:
                newState = state.generateSuccessor(0, action)
                value, _ = minimaxhelper(newState, 1, depth)
                if value > bestValue:
                    bestValue = value
                    move = action

            return bestValue, move
        
        def minValue(state: GameState, agentIndex, depth):
            bestValue = float("inf")
            move = None
            actions = state.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(state), None
            for action in actions:
                newState = state.generateSuccessor(agentIndex, action)
                if agentIndex == state.getNumAgents() - 1:
                    value, _ = minimaxhelper(newState, 0, depth+1)
                else:
                    value, _ = minimaxhelper(newState, agentIndex+1, depth)
                
                if value < bestValue:
                    bestValue = value
                    move = action

            return bestValue, move

        _, move = minimaxhelper(gameState, 0, 0)
        return move    

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """ 
    def alpha_beta(self, gamestate: GameState, alpha: float, beta: float, agent_index = 0, current_depth = 0):
        if current_depth == self.depth or gamestate.isWin() or gamestate.isLose():
            return scoreEvaluationFunction(gamestate)
    
        legal_moves = gamestate.getLegalActions(agent_index)
        num_agents = gamestate.getNumAgents()

        if agent_index == 0: # maximizing
            value = float('-inf') # temporary value that will be replaced when min gets evaluated   
            for action in legal_moves:
                successorState = gamestate.generateSuccessor(agent_index, action)
                # set agent to 1 for the next ghost
                score = self.alpha_beta(successorState, alpha, beta, 1, current_depth)
                value = max(value, score)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else: #minimizing
            value = float('inf') # temporary value that will be replaced when min gets evaluated
            for action in legal_moves: 
                successorState = gamestate.generateSuccessor(agent_index, action)
                # reset back to pacman if at num agents
                next_agent = (agent_index + 1) % num_agents
                next_depth = current_depth + 1 if next_agent == 0 else current_depth
   
                score = self.alpha_beta(successorState, alpha, beta, next_agent, next_depth)
                value = min(value, score)
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

    def getAction(self, gameState: GameState):
        alpha = float("-inf")
        beta = float("inf")
        best_value, best_action = float("-inf"), None

        legal_actions = gameState.getLegalActions(0)
        for action in legal_actions:
            successor = gameState.generateSuccessor(0, action)
            score = self.alpha_beta(successor, alpha, beta, 1, 0)
            if score > best_value:
                best_action = action
                best_value = score
        
            alpha = max(alpha, best_value)
        
        return best_action

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()

# Abbreviation
better = betterEvaluationFunction
