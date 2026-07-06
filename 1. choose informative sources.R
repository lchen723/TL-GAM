
starting_time <- Sys.time()

#### Choose informative sources (Ver1: use cv method) ####

#### data generation ####
# analysis_ind = "target_only" # c("allsource","informative","target_only") 

X_store <- NULL
boost <- NULL
onlygbev <- NULL
dat <- NULL
f_j <- NULL; f_j2 <- NULL

K <- 10   


n0<-100    # sample size of target data
n<-50     # sample size of source data
varX<-1
varME<-0.45
varNoise<-0.3^2
p_all <- 10

#### target data ####

x1 <- rnorm(n,sd=sqrt(varX))     
x2 <- rnorm(n,sd=sqrt(varX))     
X <- NULL
for (j in 1:(p_all-2)){
  tmp <- rnorm(n0,sd=sqrt(varX))      
  X <- cbind(X, tmp)                                  ### Error free covariate
}

w1<-x1+rnorm(n0,sd=sqrt(varME))                       ### Error contaminated version
w2<-x2+rnorm(n0,sd=sqrt(varME)) 

fx <- (abs(x1))^(1.5)+cos(x2)                           ### True regression function  

y<-fx+rnorm(n0,sd=sqrt(varNoise))                      ### Response 

dat0<-data.frame(y=y,w1=w1,w2=w2,x=X)
covariates <- dim(dat0)[2]-1

#### source data ####
for (k in 1:5){
  x1 <- rnorm(n,sd=sqrt(varX))     
  x2 <- rnorm(n,sd=sqrt(varX))     
  X <- NULL
  for (j in 1:(p_all-2)){
    tmp <- rnorm(n,sd=sqrt(varX))      
    X <- cbind(X, tmp)                                  ### Error free covariate
  }
  
  w1<-x1+rnorm(n,sd=sqrt(varME))                        ### Error contaminated version
  w2<-x2+rnorm(n,sd=sqrt(varME)) 
  fx <- (abs(x1))^(1.5)+cos(x2)      
  
  y<-fx+rnorm(n,sd=sqrt(varNoise))                      ### Response 
  
  dat[[k]]<-data.frame(y=y,w1=w1,w2=w2,x=X)
}

for (k in 6:K){
  x1 <- rnorm(n,sd=sqrt(varX))     
  x2 <- rnorm(n,sd=sqrt(varX))     
  X <- NULL
  for (j in 1:(p_all-2)){
    tmp <- rnorm(n,sd=sqrt(varX))      
    X <- cbind(X, tmp)                                  ### Error free covariate
  }
  
  w1<-x1+rnorm(n,sd=sqrt(varME))                     ### Error contaminated version
  w2<-x2+rnorm(n,sd=sqrt(varME)) 
  fx<-(abs(X[,1]))^(1.5)+(X[,2])^3  #sin(X[,1])+cos(X[,2]) # sin(x3)+cos(x4)  #exp(x3)+x4^3 
  
  y<-fx+rnorm(n,sd=sqrt(varNoise))                      ### Response 
  
  dat[[k]]<-data.frame(y=y,w1=w1,w2=w2,x=X)
}


p<-1
pME<-1

numComp<-3                                    ## number of components in gaussian mixture for X-distribution
SigmaME<-diag(varME,pME)
SigmaJ<-array(dim=c(numComp,pME,pME))         
mu<-array(dim=c(numComp,pME))
pComp<-array(1/numComp,dim=c(numComp,1))
for(i in 1:numComp)
{
  SigmaJ[i,,]<-diag(varX,pME)
  mu[i,]<-rep(0,pME)
}
# list required by "gbev" for measurement error model
meModel<-list(SigmaX=SigmaJ,mu=mu,SigmaME=SigmaME,pComp=pComp,numComp=numComp)


#### Informative TRY ####
R <- 4  # Let target data be divided into R folds

# randomly divide target into 4 sets of equal size # 
ind <- sample(n0,replace=FALSE)

tar <- NULL
tar[[1]] <- ind[1:(n0/R)]
tar[[2]] <- ind[(n0/R+1):(n0/R*2)]
tar[[3]] <- ind[(n0/R*2+1):(n0/R*3)]
tar[[4]] <- ind[(n0/R*3+1):(n0/R*4)]

# fit regression tree on 3 folds of target 
C0 <- 0.05  # set C0
beta_hat_0 <- NULL
beta_hat <- NULL
L0hat <- NULL
loss <- NULL
for(k in 1:K){
  loss[[k]] <- rep(NA,R)
}
loss_0 <- NULL

for(r in 1:R){
  #dat0_inf <- dat0[tar[[r]],] 
  dat0_inf <- dat0[-tar[[r]],]   # R-1 folds
  dat0_inf_r <- dat0[tar[[r]],]  # the last fold
  
  for(kk in 1:K){
    data <- NULL
    data <- rbind(dat0_inf, dat[[kk]]) # combine the R-1 folds of target and k^th source
    #data <- rbind(dat0,dat[[kk]])
    
    #### use algorithm 1 ####
    X_chosen <- NULL
    minMSE <- NULL
    F_t <- rep(0,length(data$y))
    
    res <- data$y # set initial value
    overall_MSE <- NULL; incr_MSE <- NULL 
    
    t=1
    repeat{
      res <- data$y - F_t
      dat_res <- data.frame(res=res,w1=data[,2],w2=data[,3],x=data[,-c(1,2,3)])
      
      MSE <- NULL; pred <- NULL
      x_hp <- NULL; pred_hp <- NULL
      
      for (k in 1:covariates){
        
        fit<-gbev(res~dat_res[,(k+1)],
                  data=dat_res,
                  measErrorModel=meModel,     
                  method="L2",              ## Squared error loss
                  nboost=100,               ## 1000 boosting iterations
                  lambda=0.4,               ## regularization of regression tree
                  maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                  mc=2,                     ## number of monte-carlo samples per tree build 
                  minSplit=3,               ## minimum number of obs in node to split
                  minBucket=0,              ## minimum number of obs in nodes
                  sPoints=10,               ## number of sampled candidate split points
                  intermPred=5)             ## increments of iterations to store predictions 
        
        hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
        hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
        x_hp <- cbind(x_hp, hp$x)
        pred_hp <- cbind(pred_hp, hp$pred)
        #plot(x_hp[,k],pred_hp[,k],type="l", xlab=paste("x_hp",k,sep=""), ylab=paste("pred_hp",k,sep=""))
        
        pred <- cbind( pred, predict_gbev(fit, newdata=dat_res)$pred )
        MSE[k] <- mean((res-pred[,k])^2)
        
      }
      
      #### compute the increment ####
      
      fr <- function(x) {   ## Rosenbrock Banana function
        y  <- res
        yhat <- pred[,which(MSE==min(MSE))]    
        mean( (y - x * yhat)^2 )
      }
      w <- optimize(fr,c(-100,100))$minimum
      
      # change here for transfer learning !! only compute the MSE of target data !!!
      # overall_MSE_now <- mean((data$y[1:n0]-(F_t + w * pred[,which(MSE==min(MSE))])[1:n0] )^2)
      overall_MSE_now <- mean((data$y-(F_t + w * pred[,which(MSE==min(MSE))]))^2)
      
      t <- ifelse(t==1, t, ifelse(overall_MSE_now >= (overall_MSE[t-1]*0.90),9999,t) ) # MSE decreases at least 10 %
      if(t==9999)break
      if(t==6)break
      
      #### update F_t function ####
      F_t <- F_t + w * pred[,which(MSE==min(MSE))]         # compute the function estimates for next iteration 
      
      overall_MSE[t] <- overall_MSE_now
      incr_MSE[t] <- mean( (res - w * pred[,which(MSE==min(MSE))] )^2 )
      
      X_chosen <- c( X_chosen, which(MSE==min(MSE)) )  # choose the covariate with min(MSE)
      minMSE <- c(minMSE, min(MSE))
      
      t=t+1
    }
    
    #here #loss[[kk]][r] <- sum(( data$y[1:(n0/R)] - (F_t)[1:(n0/R)] )^2)
    
    #### combine the variables chosen here ####
    a <- paste("y","~",colnames(data)[X_chosen[1]+1],sep="")
    if(length(X_chosen)>1){
      for(ll in X_chosen[-1]){
        a <- paste(a,"+",colnames(data)[ll+1],sep="")
      }
    }
    
    # For the variables chosen here, fit gbev and get the prediction of the last fold !!
    fit<-gbev(as.formula(a),  #as.name(a),#aaa,#data[,(X_chosen+1)],
              data=data,
              measErrorModel=meModel,
              method="L2",              ## Squared error loss
              nboost=100,               ## 1000 boosting iterations
              lambda=0.4,               ## regularization of regression tree
              maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
              mc=2,                     ## number of monte-carlo samples per tree build
              minSplit=3,               ## minimum number of obs in node to split
              minBucket=0,              ## minimum number of obs in nodes
              sPoints=10,               ## number of sampled candidate split points
              intermPred=5)             ## increments of iterations to store predictions

    pred <- predict_gbev(fit, newdata=dat0_inf_r)$pred
    loss[[kk]][r] <- sum((dat0_inf_r$y - pred)^2) #here
  }
}



#### compute loss_0 ####

for(r in 1:R){
  dat0_inf <- dat0[-tar[[r]],]   # R-1 folds
  dat0_inf_r <- dat0[tar[[r]],]  # the last fold
  
  data <- dat0_inf
  
  # use algorithm 1 
  X_chosen <- NULL
  minMSE <- NULL
  F_t <- rep(0,length(data$y))
  
  res <- data$y # set initial value
  overall_MSE <- NULL; incr_MSE <- NULL 
  
  t=1
  repeat{
    res <- data$y - F_t
    dat_res <- data.frame(res=res,w1=data[,2],w2=data[,3],x=data[,-c(1,2,3)])
    
    MSE <- NULL; pred <- NULL
    x_hp <- NULL; pred_hp <- NULL
    
    for (k in 1:covariates){
      
      fit<-gbev(res~dat_res[,(k+1)],
                data=dat_res,
                measErrorModel=meModel,     
                method="L2",              ## Squared error loss
                nboost=100,               ## 1000 boosting iterations
                lambda=0.4,               ## regularization of regression tree
                maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
                mc=2,                     ## number of monte-carlo samples per tree build 
                minSplit=3,               ## minimum number of obs in node to split
                minBucket=0,              ## minimum number of obs in nodes
                sPoints=10,               ## number of sampled candidate split points
                intermPred=5)             ## increments of iterations to store predictions 
      
      hcv<-cvLoss(object=fit,k=5,random=FALSE,loss="L2")
      hp<-part.dep(object=fit,varIndx=1,firstTree=1,lastTree=hcv$estIter,plt=FALSE,ngrid=(n-1))
      x_hp <- cbind(x_hp, hp$x)
      pred_hp <- cbind(pred_hp, hp$pred)
      #plot(x_hp[,k],pred_hp[,k],type="l", xlab=paste("x_hp",k,sep=""), ylab=paste("pred_hp",k,sep=""))
      
      pred <- cbind( pred, predict_gbev(fit, newdata=dat_res)$pred )
      MSE[k] <- mean((res-pred[,k])^2)
      
    }
    
    #### compute the increment ####
    
    fr <- function(x) {   ## Rosenbrock Banana function
      y  <- res
      yhat <- pred[,which(MSE==min(MSE))]    
      mean( (y - x * yhat)^2 )
    }
    w <- optimize(fr,c(-100,100))$minimum
    
    # change here for transfer learning !! only compute the MSE of target data !!!
    # overall_MSE_now <- mean((data$y[1:n0]-(F_t + w * pred[,which(MSE==min(MSE))])[1:n0] )^2)
    overall_MSE_now <- mean((data$y-(F_t + w * pred[,which(MSE==min(MSE))]))^2)
    
    t <- ifelse(t==1, t, ifelse(overall_MSE_now >= (overall_MSE[t-1]*0.90),9999,t) ) # MSE decreases at least 10 %
    if(t==9999)break
    if(t==6)break
    
    #### update F_t function ####
    F_t <- F_t + w * pred[,which(MSE==min(MSE))]         # compute the function estimates for next iteration 
    
    overall_MSE[t] <- overall_MSE_now
    incr_MSE[t] <- mean( (res - w * pred[,which(MSE==min(MSE))] )^2 )
    
    X_chosen <- c( X_chosen, which(MSE==min(MSE)) )  # choose the covariate with min(MSE)
    minMSE <- c(minMSE, min(MSE))
    
    t=t+1
  }
  
  #### combine the variables chosen here ####
  a <- paste("y","~",colnames(data)[X_chosen[1]+1],sep="")
  if(length(X_chosen)>1){
    for(ll in X_chosen[-1]){
      a <- paste(a,"+",colnames(data)[ll+1],sep="")
    }
  }
  
  # For the variables chosen here, fit gbev and get the prediction of the last fold !!
  fit<-gbev(as.formula(a),  #as.name(a),#aaa,#data[,(X_chosen+1)],
            data=data,
            measErrorModel=meModel,
            method="L2",              ## Squared error loss
            nboost=100,               ## 1000 boosting iterations
            lambda=0.4,               ## regularization of regression tree
            maxDepth=2,               ## maximum tree depth, 2 corresponds stumps
            mc=2,                     ## number of monte-carlo samples per tree build
            minSplit=3,               ## minimum number of obs in node to split
            minBucket=0,              ## minimum number of obs in nodes
            sPoints=10,               ## number of sampled candidate split points
            intermPred=5)             ## increments of iterations to store predictions
  
  pred <- predict_gbev(fit, newdata=dat0_inf_r)$pred
  loss_0[r] <- sum((dat0_inf_r$y - pred)^2) #here
  
}


#### choose the informative sources ####

# way1
Lkhat <- NULL
for(kk in 1:K){
  Lkhat[kk] <- sum(loss[[kk]])
}

which(Lkhat<=mean(Lkhat))

# way2
sigma <- sd(loss_0)

L0hat <- sum(loss_0)
which( (Lkhat-L0hat)/L0hat < 0.2 )

# 分成R等分，每次用R-1份跟k^th source 做algorithm 1，然後用把求出來的variables丟進gbev，
# 並用最後那份target放進model predict，看predict結果是否跟真實y很靠近。

p_all; n0; n; varME

ending_time <- Sys.time()
process_time <- difftime(ending_time, starting_time, units = "mins")

process_time
setwd("C:/Users/User/Documents/RJ")
#paste("p=",p_all,"_n0=", n0,"_nk=", n,"_", varME,".RData",sep="")
save.image(paste("p=",p_all,"_n0=", n0,"_nk=", n,"_", varME,".RData",sep=""))
#load(paste("p=",p_all,"_n0=", n0,"_nk=", n,"_", varME,".RData",sep=""))
