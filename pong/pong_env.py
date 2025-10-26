import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import sys
import math

class ContinuousPongEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 60}
    
    def __init__(self, render_mode=None):
        super(ContinuousPongEnv, self).__init__()
        
        # Constants
        '''self.TABLE_WIDTH = 160 #800
        self.TABLE_HEIGHT = 210 #400
        self.PADDLE_WIDTH = 2 #15
        self.PADDLE_HEIGHT = 8 #80
        self.BALL_RADIUS = 1 #10
        self.PADDLE_SPEED = 1.32 #8
        self.INITIAL_BALL_SPEED = math.sqrt(2) #4
        self.SCORING_REWARD = 1
        self.PADDLE_MARGIN = 8 #20  # Distance from table edge'''

        self.TABLE_WIDTH = 400
        self.TABLE_HEIGHT = 200
        self.PADDLE_WIDTH = 12
        self.PADDLE_HEIGHT = 50
        self.BALL_RADIUS = 4
        self.PADDLE_SPEED = 4
        self.INITIAL_BALL_SPEED = 4
        self.SCORING_REWARD = 1.0
        self.PADDLE_MARGIN = 20

        self.timestep = 0
        self.max_timesteps = 2500
        
        # Action space: y-velocity for both paddles in range [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # Observation space: ball_x, ball_y, ball_vx, ball_vy, paddle0_y, paddle1_y
        self.observation_space = spaces.Box(
            low=np.array([
                -self.TABLE_WIDTH/2 + self.BALL_RADIUS,
                -self.TABLE_HEIGHT/2 + self.BALL_RADIUS,
                -np.inf, -np.inf,
                -self.TABLE_HEIGHT/2 + self.PADDLE_HEIGHT/2,
                -self.TABLE_HEIGHT/2 + self.PADDLE_HEIGHT/2
            ]),
            high=np.array([
                self.TABLE_WIDTH/2 - self.BALL_RADIUS,
                self.TABLE_HEIGHT/2 - self.BALL_RADIUS,
                np.inf, np.inf,
                self.TABLE_HEIGHT/2 - self.PADDLE_HEIGHT/2,
                self.TABLE_HEIGHT/2 - self.PADDLE_HEIGHT/2
            ]),
            dtype=np.float32
        )
        
        # Rendering setup
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.screen = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize ball position and velocity
        self.ball_pos = np.array([0.0, 0.0], dtype=np.float32)

        self.timestep = 0
        
        # Start with random direction but always toward one of the players
        angle = self.np_random.uniform(-np.pi/4, np.pi/4)
        direction = 1 if self.np_random.random() > 0.5 else -1
        speed = self.INITIAL_BALL_SPEED
        self.ball_vel = np.array([
            direction * speed * np.cos(angle),
            speed * np.sin(angle)
        ], dtype=np.float32)
        
        # Initialize paddle positions (centered vertically)
        self.paddle0_pos = np.array([-self.TABLE_WIDTH/2 + self.PADDLE_MARGIN, 0.0], dtype=np.float32)
        self.paddle1_pos = np.array([self.TABLE_WIDTH/2 - self.PADDLE_MARGIN, 0.0], dtype=np.float32)
        
        # Reset scoring
        self.done = False
        
        observation = self._get_obs()
        info = {}
        
        return observation, info
    
    def step(self, action):
        # Normalize actions to ensure they're in [-1, 1]
        action = np.clip(action, -1.0, 1.0)

        #reward = np.array([0.0, 0.0])
        
        # Update paddle positions based on actions
        self.paddle0_pos[1] += action[0] * self.PADDLE_SPEED
        self.paddle1_pos[1] += action[1] * self.PADDLE_SPEED
        
        # Keep paddles within bounds
        paddle_min_y = -self.TABLE_HEIGHT/2 + self.PADDLE_HEIGHT/2
        paddle_max_y = self.TABLE_HEIGHT/2 - self.PADDLE_HEIGHT/2
        self.paddle0_pos[1] = np.clip(self.paddle0_pos[1], paddle_min_y, paddle_max_y)
        self.paddle1_pos[1] = np.clip(self.paddle1_pos[1], paddle_min_y, paddle_max_y)
        
        # Update ball position
        self.ball_pos += self.ball_vel
        
        # Check for collisions with top/bottom walls
        if (self.ball_pos[1] <= -self.TABLE_HEIGHT/2 + self.BALL_RADIUS or 
            self.ball_pos[1] >= self.TABLE_HEIGHT/2 - self.BALL_RADIUS):
            self.ball_vel[1] = -self.ball_vel[1]  # Reflect y-velocity
        
        # Check for collisions with paddles
        reward = np.array([0.0, 0.0], dtype=np.float32)
        self.done = False
        
        # Paddle 0 (left)
        if (self.ball_pos[0] - self.BALL_RADIUS <= self.paddle0_pos[0] + self.PADDLE_WIDTH/2 and
            self.ball_pos[0] >= self.paddle0_pos[0] - self.PADDLE_WIDTH/2 and
            self.ball_vel[0] < 0):
            
            if (self.ball_pos[1] + self.BALL_RADIUS >= self.paddle0_pos[1] - self.PADDLE_HEIGHT/2 and
                self.ball_pos[1] - self.BALL_RADIUS <= self.paddle0_pos[1] + self.PADDLE_HEIGHT/2):
                
                self.ball_vel[0] = -self.ball_vel[0]  # Reflect x-velocity
                #reward += np.array([0.1, 0.0])
        
        # Paddle 1 (right)
        if (self.ball_pos[0] + self.BALL_RADIUS >= self.paddle1_pos[0] - self.PADDLE_WIDTH/2 and
            self.ball_pos[0] <= self.paddle1_pos[0] + self.PADDLE_WIDTH/2 and
            self.ball_vel[0] > 0):
            
            if (self.ball_pos[1] + self.BALL_RADIUS >= self.paddle1_pos[1] - self.PADDLE_HEIGHT/2 and
                self.ball_pos[1] - self.BALL_RADIUS <= self.paddle1_pos[1] + self.PADDLE_HEIGHT/2):
                
                self.ball_vel[0] = -self.ball_vel[0]  # Reflect x-velocity
                #reward += np.array([0.0, 0.1])
        
        # Check for scoring
        if self.ball_pos[0] < -self.TABLE_WIDTH/2:
            # Player 1 scores
            reward += np.array([-self.SCORING_REWARD, self.SCORING_REWARD], dtype=np.float32)
            self.done = True
        elif self.ball_pos[0] > self.TABLE_WIDTH/2:
            # Player 0 scores
            reward += np.array([self.SCORING_REWARD, -self.SCORING_REWARD], dtype=np.float32)
            self.done = True
        
        self.timestep += 1 # Increment timestep
        observation = self._get_obs()
        terminated = self.done
        truncated = False
        #truncated = False  # We don't use truncation in this environment
        if self.timestep >= self.max_timesteps:
            truncated = True
            #reward += np.array([1.0, 1.0], dtype=np.float32)
        
        info = {}
        
        return observation, reward, terminated, truncated, info
    
    def _get_obs(self):
        return np.array([
            self.ball_pos[0]/(0.5 * self.TABLE_WIDTH), 
            self.ball_pos[1]/(0.5 * self.TABLE_HEIGHT),
            self.ball_vel[0]/self.INITIAL_BALL_SPEED,
            self.ball_vel[1]/self.INITIAL_BALL_SPEED,
            self.paddle0_pos[1]/(self.TABLE_HEIGHT * 0.5 - self.PADDLE_HEIGHT * 0.5),
            self.paddle1_pos[1]/(self.TABLE_HEIGHT * 0.5 - self.PADDLE_HEIGHT * 0.5)
        ], dtype=np.float32)
    
    def render(self):
        if self.render_mode is None:
            return
        
        if self.window is None and self.render_mode == "human":
            pygame.init()
            self.window = pygame.display.set_mode((self.TABLE_WIDTH, self.TABLE_HEIGHT))
            pygame.display.set_caption("Continuous Pong")
        
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.Clock()
        
        # Create surface if needed for rgb_array mode
        if self.screen is None:
            self.screen = pygame.Surface((self.TABLE_WIDTH, self.TABLE_HEIGHT))
        
        # Fill background
        self.screen.fill((0, 0, 0))
        
        # Convert coordinates from center-origin to top-left origin
        def center_to_screen(pos):
            return (pos[0] + self.TABLE_WIDTH/2, pos[1] + self.TABLE_HEIGHT/2)
        
        # Draw middle line
        pygame.draw.line(
            self.screen, 
            (50, 50, 50), 
            (self.TABLE_WIDTH/2, 0), 
            (self.TABLE_WIDTH/2, self.TABLE_HEIGHT), 
            2
        )
        
        # Draw paddles
        paddle0_rect = pygame.Rect(
            0, 0, 
            self.PADDLE_WIDTH, 
            self.PADDLE_HEIGHT
        )
        paddle0_rect.center = center_to_screen(self.paddle0_pos)
        pygame.draw.rect(self.screen, (255, 255, 255), paddle0_rect)
        
        paddle1_rect = pygame.Rect(
            0, 0, 
            self.PADDLE_WIDTH, 
            self.PADDLE_HEIGHT
        )
        paddle1_rect.center = center_to_screen(self.paddle1_pos)
        pygame.draw.rect(self.screen, (255, 255, 255), paddle1_rect)
        
        # Draw ball
        ball_pos_screen = center_to_screen(self.ball_pos)
        pygame.draw.circle(self.screen, (255, 255, 255), ball_pos_screen, self.BALL_RADIUS)
        
        if self.render_mode == "human":
            # Copy from internal screen to window
            self.window.blit(self.screen, (0, 0))
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            
            # Handle window close event
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), 
                axes=(1, 0, 2)
            )
    
    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
            self.clock = None
            self.screen = None

# Example of using the environment
if __name__ == "__main__":
    env = ContinuousPongEnv(render_mode="human")
    observation, info = env.reset()
    
    for _ in range(1000):
        # Random actions for demonstration
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        
        env.render()
        
        if terminated:
            observation, info = env.reset()
    
    env.close()