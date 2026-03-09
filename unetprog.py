import torch
import torch.nn as nn

class Unet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, depth=4, features_start=64):
        """
        U-Net configurable
        
        Args:
            in_channels: nombre de canaux d'entrée (3 pour RGB)
            out_channels: nombre de classes en sortie (2 pour fond/cheveux)
            depth: profondeur du réseau (nombre de niveaux d'encodeur)
            features_start: nombre de features au premier niveau
        """
        super().__init__()
        
        self.depth = depth
        self.features_start = features_start
        
        # Encodeur
        self.encoders = nn.ModuleList()
        encoder_features = features_start
        
        for i in range(depth):
            in_feats = in_channels if i == 0 else encoder_features // 2
            out_feats = encoder_features
            
            self.encoders.append(
                ConvBlock(in_feats, out_feats, n_convs=2)
            )
            
            encoder_features *= 2
        
        # Goulot d'étranglement (bottleneck)
        self.bottleneck = ConvBlock(encoder_features // 2, encoder_features, n_convs=2)
        
        # Décodeur
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        
        decoder_features = encoder_features
        
        for i in range(depth):
            decoder_features = decoder_features // 2
            
            self.upsamples.append(
                nn.ConvTranspose2d(encoder_features, decoder_features, 
                                   kernel_size=4, stride=2, padding=1)
            )
            
            self.skip_convs.append(
                nn.Conv2d(2 * decoder_features, decoder_features, kernel_size=1)
            )
            
            self.decoders.append(
                ConvBlock(decoder_features, decoder_features, n_convs=2)
            )
            
            encoder_features = encoder_features // 2
        
        # Couche de sortie
        self.final_conv = nn.Conv2d(decoder_features, out_channels, kernel_size=1)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        skip_connections = []
        
        # Encodeur
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
            x = nn.MaxPool2d(2)(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Décodeur avec skip connections
        for i, (upsample, skip_conv, decoder) in enumerate(
            zip(self.upsamples, self.skip_convs, self.decoders)
        ):
            x = upsample(x)
            skip = skip_connections[-(i+1)]
            
            # Ajustement des tailles si nécessaire
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:])
            
            x = torch.cat([x, skip], dim=1)
            x = skip_conv(x)
            x = decoder(x)
        
        x = self.dropout(x)
        x = self.final_conv(x)  # Pas de softmax - CrossEntropy le fait
        
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, n_convs=2):
        super().__init__()
        
        layers = []
        for i in range(n_convs):
            conv = nn.Conv2d(
                in_channels if i == 0 else out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            )
            layers.extend([
                conv,
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ])
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)