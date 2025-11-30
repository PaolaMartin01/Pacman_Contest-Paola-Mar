# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import contest.util as util

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --red_opts and --blue_opts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """
    A base class for reflex agents that choose score-maximizing actions
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)

        # Track last seen positions and last seen timestamps for opponents
        self.last_seen = {opp: None for opp in self.get_opponents(game_state)}
        self.last_seen_time = {opp: None for opp in self.get_opponents(game_state)}
        # Patrol targets: compute a few good defensive patrol points (midline and chokepoints)
        self.patrol_points = self.compute_patrol_points(game_state)

    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)
        self.update_last_seen(game_state)

        my_state = game_state.get_agent_state(self.index)

        # ---------- 1) SAFETY FILTERS ONLY WHEN WE ARE PACMAN ----------
        if my_state.is_pacman:
            safe_actions = []
            tunnel_safe_actions = []

            # FILTER ACTIONS TO AVOID DANGEROUS GHOSTS & DEAD-ENDS
            for action in actions:
                successor = self.get_successor(game_state, action)
                succ_state = successor.get_agent_state(self.index)
                my_pos = succ_state.get_position()

                # Capsules after taking this action
                capsules_succ = self.get_capsules(successor)
                stepping_on_capsule = (
                    my_pos is not None and capsules_succ and my_pos in capsules_succ
                )

                # Recompute dangerous ghosts relative to the successor state
                enemies_succ = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
                dangerous_ghosts_succ = [
                    e for e in enemies_succ
                    if not e.is_pacman and e.get_position() is not None and e.scared_timer == 0
                ]

                # -------- immediate safety: avoid ghosts within distance 2,
                # EXCEPT if we are stepping onto a capsule tile --------
                safe = True
                if not stepping_on_capsule:
                    for ghost in dangerous_ghosts_succ:
                        if self.get_maze_distance(my_pos, ghost.get_position()) <= 2:
                            safe = False
                            break

                if safe:
                    safe_actions.append(action)

                # -------- dead-end / tunnel check --------
                exits = self.count_legal_neighbors(successor, my_pos)
                if exits > 1:
                    # not a deadend
                    tunnel_safe_actions.append(action)
                else:
                    # deadend, check for nearby ghosts (more conservative: threshold 6)
                    dangerous = False
                    for ghost in dangerous_ghosts_succ:
                        if self.get_maze_distance(my_pos, ghost.get_position()) <= 6:
                            dangerous = True
                            break
                    # allow this action if the dead-end is far from ghosts
                    # OR we are stepping onto a capsule (boníssima jugada)
                    if not dangerous or stepping_on_capsule:
                        tunnel_safe_actions.append(action)

            # combine filters with intersection, but keep fallback
            filtered_actions = list(actions)

            if safe_actions:
                filtered_actions = [a for a in filtered_actions if a in safe_actions]

            if tunnel_safe_actions:
                filtered_actions = [a for a in filtered_actions if a in tunnel_safe_actions]

            if filtered_actions:
                actions = filtered_actions
        # ---------- END SAFETY FILTERS WHEN PACMAN ----------

        # ---------- 2) RETURN-HOME LOGIC WHEN CARRYING FOOD ----------
        agent_state_current = game_state.get_agent_state(self.index)
        carrying = getattr(agent_state_current, 'num_carrying', 0)

        CARRY_LIMIT = 3          # how many pellets before we really want to go home
        NEAR_FOOD_DIST = 2       # distance considered "boletes juntes"
        SAFE_GHOST_MARGIN = 3    # safe radius around ghosts

        if carrying > 0:
            my_pos = agent_state_current.get_position()
            food_list = self.get_food(game_state).as_list()

            extra_food_nearby_and_safe = False
            if food_list and my_pos is not None:
                # nearest remaining food on enemy side
                min_food_dist = min(self.get_maze_distance(my_pos, f) for f in food_list)

                if min_food_dist <= NEAR_FOOD_DIST:
                    # check if area is relatively safe from ghosts
                    enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
                    dangerous_ghosts = [
                        e for e in enemies
                        if (not e.is_pacman) and e.get_position() is not None and e.scared_timer == 0
                    ]
                    safe_from_ghosts = True
                    for g in dangerous_ghosts:
                        if self.get_maze_distance(my_pos, g.get_position()) <= SAFE_GHOST_MARGIN:
                            safe_from_ghosts = False
                            break

                    if safe_from_ghosts:
                        extra_food_nearby_and_safe = True

            # decide: stay to eat more or go home
            if carrying >= CARRY_LIMIT or not extra_food_nearby_and_safe:
                # (a) if any action immediately returns us home (not pacman), do it
                for action in actions:
                    succ = self.get_successor(game_state, action)
                    succ_agent = succ.get_agent_state(self.index)
                    if not succ_agent.is_pacman:
                        return action

                # (b) otherwise, choose action that minimizes distance to home/start
                best_action = None
                best_dist = float('inf')
                for action in actions:
                    succ = self.get_successor(game_state, action)
                    pos2 = succ.get_agent_state(self.index).get_position()
                    if self.start is not None and pos2 is not None:
                        dist = self.get_maze_distance(pos2, self.start)
                    else:
                        dist = float('inf')
                    if dist < best_dist:
                        best_dist = dist
                        best_action = action
                if best_action is not None:
                    return best_action
        # ---------- END RETURN-HOME LOGIC ----------

        # ---------- 3) ENDGAME: IF FEW FOOD LEFT, GO STRAIGHT HOME ----------
        food_left = len(self.get_food(game_state).as_list())
        if food_left <= 2:
            best_dist = 9999
            best_action = None
            for action in actions:
                successor = self.get_successor(game_state, action)
                pos2 = successor.get_agent_position(self.index)
                dist = self.get_maze_distance(self.start, pos2)
                if dist < best_dist:
                    best_action = action
                    best_dist = dist
            return best_action

        # ---------- 4) NORMAL CASE: USE FEATURES/EVALUATE ----------
        values = [self.evaluate(game_state, a) for a in actions]
        max_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == max_value]

        return random.choice(best_actions)
    def count_legal_neighbors(self, game_state, pos):
        x, y = nearest_point(pos)
        walls = game_state.get_walls()

        neighbors = [(x+1, y), (x-1, y), (x, y+1), (x, y-1)]
        count = 0
        for nx, ny in neighbors:
            # guard against out-of-bounds using Grid attributes
            if 0 <= nx < walls.width and 0 <= ny < walls.height:
                if not walls[nx][ny]:
                    count += 1
        return count
    
    def update_last_seen(self, game_state):
        t = len(self.observation_history)
        for opp in self.get_opponents(game_state):
            pos = game_state.get_agent_position(opp)  # None if unobserved
            if pos is not None:
                self.last_seen[opp] = pos
                self.last_seen_time[opp] = t
    
    def compute_patrol_points(self, game_state, num_points=3):
        walls = game_state.get_walls()
        width = walls.width
        halfway = width // 2
        pts = []

        # look around the midline for positions that are not walls
        for y in range(1, walls.height - 1):
            for dx in [-1, 0, 1]:
                x = halfway + dx if self.red else halfway - 1 - dx
                if 0 <= x < walls.width and not walls[x][y]:
                    # prefer cells with few exits (choke)
                    exits = self.count_legal_neighbors(game_state, (x, y))
                    pts.append(((x, y), exits))

        pts.sort(key=lambda p: p[1])  # fewest exits first (choke)
        unique_pts = []
        for p, _ in pts:
            if p not in unique_pts:
                unique_pts.append(p)
            if len(unique_pts) >= num_points:
                break

        # fallback: some random legal positions near midline
        if not unique_pts:
            for y in range(1, walls.height - 1):
                x = halfway
                if not walls[x][y]:
                    unique_pts.append((x, y))
                    if len(unique_pts) >= num_points:
                        break
        return unique_pts

    def get_successor(self, game_state, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            # Only half a grid position was covered
            return successor.generate_successor(self.index, action)
        else:
            return successor

    def evaluate(self, game_state, action):
        """
        Computes a linear combination of features and feature weights
        """
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        """
        Returns a counter of features for the state
        """
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        """
        Normally, weights do not depend on the game state.  They can be either
        a counter or a dictionary.
        """
        return {'successor_score': 1.0}


class OffensiveReflexAgent(ReflexCaptureAgent):
    """
  A reflex agent that seeks food. This is an agent
  we give you to get an idea of what an offensive agent might look like,
  but it is by no means the best or only way to build an offensive agent.
  """
class OffensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that:
      - seeks food,
      - avoids visible non-scared ghosts,
      - goes towards capsules when in danger,
      - and chases nearby scared ghosts when it is Pacman.
    """

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        succ_state = successor.get_agent_state(self.index)
        my_pos = succ_state.get_position()

        # ---- FOOD ----
        food_list = self.get_food(successor).as_list()
        # fewer enemy food dots = better
        features['successor_score'] = -len(food_list)

        if food_list and my_pos is not None:
            min_distance = min(self.get_maze_distance(my_pos, food) for food in food_list)
            features['distance_to_food'] = min_distance
        else:
            features['distance_to_food'] = 0

        # ---- ENEMIES: split into dangerous vs scared ghosts ----
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        dangerous_ghosts = []
        scared_ghosts = []

        for e in enemies:
            pos = e.get_position()
            if pos is None:
                continue
            if not e.is_pacman:
                if e.scared_timer == 0:
                    dangerous_ghosts.append(e)
                else:
                    scared_ghosts.append(e)

        # ---- DANGEROUS GHOSTS (ONLY MATTER IF WE ARE PACMAN) ----
        if succ_state.is_pacman and dangerous_ghosts and my_pos is not None:
            ghost_dists = [self.get_maze_distance(my_pos, e.get_position()) for e in dangerous_ghosts]
            features['dangerous_ghost_distance'] = min(ghost_dists)
        elif succ_state.is_pacman:
            # pacman però sense fantasmes visibles: relativament segur
            features['dangerous_ghost_distance'] = 5
        else:
            # som ghost al nostre camp -> els fantasmes no ens maten, no cal por
            features['dangerous_ghost_distance'] = 0

        # ---- SCARED GHOSTS (ONLY IF WE ARE PACMAN) ----
        if succ_state.is_pacman and scared_ghosts and my_pos is not None:
            scared_dists = [self.get_maze_distance(my_pos, e.get_position()) for e in scared_ghosts]
            features['scared_ghost_distance'] = min(scared_dists)
        else:
            features['scared_ghost_distance'] = 0

        # ---- CAPSULES (ONLY RELEVANT IF WE ARE PACMAN IN DANGER) ----
        capsules = self.get_capsules(successor)
        if succ_state.is_pacman and dangerous_ghosts and capsules and my_pos is not None:
            cap_dists = [self.get_maze_distance(my_pos, c) for c in capsules]
            features['distance_to_capsule'] = min(cap_dists)
        else:
            features['distance_to_capsule'] = 0

        return features

    def get_weights(self, game_state, action):
        return {
            'successor_score':        100,   # reducing enemy food is very important
            'distance_to_food':      -1,     # closer to food = better
            'dangerous_ghost_distance': 5,   # farther from dangerous ghosts = better
            'scared_ghost_distance': -2,     # closer to scared ghosts = better
            'distance_to_capsule':   -3,     # when in danger, closer to capsule = better
        }


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that keeps its side Pacman-free. Again,
    this is to give you an idea of what a defensive agent
    could be like.  It is not the best or only way to make
    such an agent.
    """

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # Are we on defense?
        features['on_defense'] = 1
        if my_state.is_pacman:
            features['on_defense'] = 0

        # invaders
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        invaders = [e for e in enemies if e.is_pacman and e.get_position() is not None]
        features['num_invaders'] = len(invaders)
        if len(invaders) > 0:
            dists = [self.get_maze_distance(my_pos, a.get_position()) for a in invaders]
            features['invader_distance'] = min(dists)

        # Patrol: if no invaders known, move toward patrol points
        if features['num_invaders'] == 0 :
            # distance to nearest patrol point
            if hasattr(self, 'patrol_points') and self.patrol_points:
                dists = [self.get_maze_distance(my_pos, p) for p in self.patrol_points]
                features['dist_to_patrol'] = min(dists)
            else:
                # fallback: stay near midline/start
                if self.start is not None and my_pos is not None:
                    features['dist_to_start'] = self.get_maze_distance(my_pos, self.start)

        # penalize STOP and reversing
        if action == Directions.STOP:
            features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev:
            features['reverse'] = 1

        # dead-end avoidance: if successor is in a dead-end and invader is far, penalize
        exits = self.count_legal_neighbors(successor, my_pos)
        features['exits'] = exits  # higher is better

        return features


    def get_weights(self, game_state, action):
        # Base static weights you can tune
        weights = {
            'num_invaders': -1000,    # strongly prefer zero invaders
            'on_defense': 100,        # prefer to remain a ghost (on defense)
            'invader_distance': -10,  # closer invader -> higher value
            'dist_to_patrol': -1,     # stay near patrol points if idle
            'dist_to_start': -0.5,
            'stop': -100,
            'reverse': -2,
            'exits': 2,               # prefer places with more exits (avoid dead ends)
        }

        # dynamic adjustments
        # If the other team has eaten many of our dots, become more aggressive on defense
        food_left = self.get_food_you_are_defending(game_state).count()
        total = float(game_state.data.layout.total_food) if hasattr(game_state.data.layout, 'total_food') else 60.0
        # When few defended-food left -> higher weight on invaders
        if food_left <= max(3, int(total * 0.1)):
            weights['num_invaders'] *= 2
            weights['on_defense'] *= 1.5

        # if scared timer on us is positive, avoid contact (penalize invader proximity less)
        my_state = game_state.get_agent_state(self.index)
        if my_state.scared_timer > 0:
            weights['invader_distance'] = 2  # do not chase invaders if you're scared

        return weights